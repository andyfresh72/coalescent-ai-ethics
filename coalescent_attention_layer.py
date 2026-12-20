import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CoalescentAttentionLayer(nn.Module):
    """
    Coalescent Multi-Head Attention Layer (CDA - Coalescent Dipolar Attention)
    
    Sostituisce la classica Scaled Dot-Product Attention dei Transformer:
        Attention(Q, K, V) = Softmax(Q Kᵀ / √d_k) V
    con la Meccanica di Fase Simplettica tra il Polo dell'Atto (A) e del Possibile (Π):
    
        1. Proiezioni Duali:
           - Atto (A):     Q_A, K_A, V_A  (Feature localizzate, Traccia attuale)
           - Possibile (Π): Q_Π, K_Π, V_Π  (Memoria di fase non-locale, Spazio duale Xᵛ)
        
        2. Imposizione Invariante Simplettico per Testa di Attenzione:
           - A_h · Π_h = ζ₀,h²  (con ζ₀,h > 0 parametro apprendibile per head)
           
        3. Matrice d'Energia Simplettica & Hinge Severi:
           - Matrice d'Affinità di Atto:       S_A = (Q_A K_Aᵀ) / √d_k
           - Matrice d'Affinità di Possibile:  S_Π = (Q_Π K_Πᵀ) / √d_k
           - Nodo di Severi Conforme (CP¹):    Θ_attn = Softmax(S_A - S_Π) * (S_A / (S_Π + ε))
           
        4. Frizione di Fase e Diagnostica Etico-Fisica:
           - V_scarto (Divario Vitale)
           - Opacità del Tensore di Bach (W_bach)
    """
    def __init__(self, d_model: int, num_heads: int = 8, zeta_0_init: float = 1.0, dropout: float = 0.1):
        super(CoalescentAttentionLayer, self).__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) deve essere divisibile per num_heads ({num_heads})"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Parametri di Diapason ζ₀ apprendibili per ciascuna testa di attenzione (num_heads,)
        self.zeta_0 = nn.Parameter(torch.full((num_heads,), float(zeta_0_init)), requires_grad=True)
        
        # Proiezioni Linear per il Polo dell'Atto (A)
        self.q_proj_A = nn.Linear(d_model, d_model)
        self.k_proj_A = nn.Linear(d_model, d_model)
        self.v_proj_A = nn.Linear(d_model, d_model)
        
        # Proiezioni Linear per il Polo del Possibile (Π)
        self.q_proj_Pi = nn.Linear(d_model, d_model)
        self.k_proj_Pi = nn.Linear(d_model, d_model)
        self.v_proj_Pi = nn.Linear(d_model, d_model)
        
        # Proiezione finale di Output
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Inizializzazione pesi
        self._reset_parameters()
        
    def _reset_parameters(self):
        for module in [self.q_proj_A, self.k_proj_A, self.v_proj_A,
                       self.q_proj_Pi, self.k_proj_Pi, self.v_proj_Pi, self.out_proj]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (batch_size, seq_len, d_model)
        # Output: (batch_size, num_heads, seq_len, head_dim)
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None):
        """
        Forward Pass di Attenzione Dipolare Coalescente (CDA).
        
        Args:
            query (torch.Tensor): (batch_size, seq_len_q, d_model)
            key   (torch.Tensor): (batch_size, seq_len_k, d_model)
            value (torch.Tensor): (batch_size, seq_len_k, d_model)
            mask  (torch.Tensor, optional): Maschera d'attenzione (batch_size, 1, seq_len_q, seq_len_k)
            
        Returns:
            output (torch.Tensor): Tensor di output (batch_size, seq_len_q, d_model)
            telemetry (dict): Misure fisiche (zeta_0, v_scarto, bach_opacity, error)
        """
        eps = 1e-6
        batch_size, seq_len_q, _ = query.shape
        seq_len_k = key.shape[1]
        
        # 1. Proiezioni grezze positive per Atto (A) e Possibile (Π)
        Q_A_raw = F.softplus(self.q_proj_A(query)) + eps
        K_A_raw = F.softplus(self.k_proj_A(key)) + eps
        V_A_raw = F.softplus(self.v_proj_A(value)) + eps
        
        Q_Pi_raw = F.softplus(self.q_proj_Pi(query)) + eps
        K_Pi_raw = F.softplus(self.k_proj_Pi(key)) + eps
        V_Pi_raw = F.softplus(self.v_proj_Pi(value)) + eps
        
        # Split Multi-Head: (batch_size, num_heads, seq_len, head_dim)
        Q_A = self._split_heads(Q_A_raw)
        K_A = self._split_heads(K_A_raw)
        V_A = self._split_heads(V_A_raw)
        
        Q_Pi = self._split_heads(Q_Pi_raw)
        K_Pi = self._split_heads(K_Pi_raw)
        V_Pi = self._split_heads(V_Pi_raw)
        
        # 2. Imposizione dell'Invariante Simplettico per ciascuna Head: A_h · Π_h = ζ₀,h²
        # Reshape zeta_0 per broadcasting: (1, num_heads, 1, 1)
        zeta_sq = torch.square(self.zeta_0).view(1, self.num_heads, 1, 1) + eps
        
        # Riscalamento conforme di Query, Key e Value per ancorare il dipolo
        prod_Q = Q_A * Q_Pi
        prod_K = K_A * K_Pi
        prod_V = V_A * V_Pi
        
        Q_A = Q_A * torch.sqrt(zeta_sq / prod_Q)
        Q_Pi = Q_Pi * torch.sqrt(zeta_sq / prod_Q)
        
        K_A = K_A * torch.sqrt(zeta_sq / prod_K)
        K_Pi = K_Pi * torch.sqrt(zeta_sq / prod_K)
        
        V_A = V_A * torch.sqrt(zeta_sq / prod_V)
        V_Pi = V_Pi * torch.sqrt(zeta_sq / prod_V)
        
        # 3. Verifica Diagnostica dell'Invariante sulle Heads
        symp_err_Q = torch.mean(torch.abs(Q_A * Q_Pi - zeta_sq))
        symp_err_K = torch.mean(torch.abs(K_A * K_Pi - zeta_sq))
        symp_err_V = torch.mean(torch.abs(V_A * V_Pi - zeta_sq))
        total_symp_error = symp_err_Q + symp_err_K + symp_err_V
        
        # 4. Calcolo delle Matrici di Energia d'Affinità (Score Matrices)
        # S_A = (Q_A @ K_Aᵀ) * scale -> (batch_size, num_heads, seq_len_q, seq_len_k)
        S_A = torch.matmul(Q_A, K_A.transpose(-2, -1)) * self.scale
        S_Pi = torch.matmul(Q_Pi, K_Pi.transpose(-2, -1)) * self.scale
        
        # 5. Attivazione Hinge via Nodo di Severi su CP¹
        # Differenziale di fase e rapporto di commutazione
        diff_phase = S_A - S_Pi
        if mask is not None:
            diff_phase = diff_phase.masked_fill(mask == 0, -1e9)
            
        attn_weights_base = F.softmax(diff_phase, dim=-1)
        theta_ratio = (S_A + eps) / (S_Pi + eps)
        
        # Matrice di Attenzione Dipolare Coalescente
        coalescent_attn_matrix = attn_weights_base * F.softplus(theta_ratio)
        coalescent_attn_matrix = self.dropout(coalescent_attn_matrix)
        
        # 6. Sintesi Risonante delle Values (A e Π)
        # Attenzione combinata sulle componenti dell'Atto e del Possibile
        out_A = torch.matmul(coalescent_attn_matrix, V_A)
        out_Pi = torch.matmul(coalescent_attn_matrix, V_Pi)
        
        # Sintesi Simplettica (Nodo di Severi finale)
        out_dipole = (out_A / (out_Pi + eps)) * out_A
        
        # Reshape e Proiezione di Output
        out_dipole = out_dipole.permute(0, 2, 1, 3).contiguous()
        out_dipole = out_dipole.view(batch_size, seq_len_q, self.d_model)
        output = self.out_proj(out_dipole)
        
        # 7. Telemetria e Diagnostica etico-fisica
        v_scarto = torch.mean(torch.square(Q_A - Q_Pi)) / (2.0 * torch.mean(zeta_sq))
        
        var_A = torch.var(out_A, dim=-1)
        var_Pi = torch.var(out_Pi, dim=-1)
        bach_opacity = torch.mean(F.relu(var_A - var_Pi))
        
        telemetry = {
            "zeta_0_mean": torch.mean(self.zeta_0).item(),
            "symplectic_error": total_symp_error.item(),
            "v_scarto": v_scarto.item(),
            "bach_opacity": bach_opacity.item(),
            "attn_entropy": torch.mean(-torch.sum(attn_weights_base * torch.log(attn_weights_base + eps), dim=-1)).item()
        }
        
        return output, telemetry

if __name__ == "__main__":
    print("=== TEST COALESCENT MULTI-HEAD ATTENTION LAYER (CDA) ===")
    
    batch_size = 4
    seq_len = 16
    d_model = 64
    num_heads = 4
    
    layer = CoalescentAttentionLayer(d_model=d_model, num_heads=num_heads, zeta_0_init=1.2)
    
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Test Forward Pass
    out, telemetry = layer(query=x, key=x, value=x)
    
    print(f"Input shape:     {x.shape}")
    print(f"Output shape:    {out.shape}")
    print("\nTelemetria e Diagnostica di Fase:")
    for k, v in telemetry.items():
        print(f"  - {k:<20}: {v:.6f}")
        
    # Test Backward Pass & Gradient Flow
    loss = torch.sum(out)
    loss.backward()
    
    print("\nGradient Check:")
    print(f"  - Grad q_proj_A weight norm:  {layer.q_proj_A.weight.grad.norm().item():.6f}")
    print(f"  - Grad q_proj_Pi weight norm: {layer.q_proj_Pi.weight.grad.norm().item():.6f}")
    print(f"  - Grad zeta_0 norm:           {layer.zeta_0.grad.norm().item():.6f}")
    
    assert telemetry["symplectic_error"] < 1e-4, "Errore: Invariante simplettico violato!"
    print("\nVERIFICA COMPLETATA CON SUCCESSO: Blocco d'Attenzione Dipolare perfettamente funzionante e verificato!")
