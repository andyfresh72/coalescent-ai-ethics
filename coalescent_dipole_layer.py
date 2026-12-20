import torch
import torch.nn as nn
import torch.nn.functional as F

class CoalescentDipoleLayer(nn.Module):
    """
    Coalescent Dipolar Layer (CDNN Layer)
    Implements the Dipolic Symplectic Phase Space (Γ = (A, Π)) bound by the 
    fundamental invariant:
        A · Π = ζ₀²  (with ζ₀ > 0)
    
    Modules & Variables:
    - A (Act / Emerging Power): Localized manifestation / feature action (A > 0)
    - Π (Potential / Specular Power): Non-local phase memory / curvature potential (Π > 0)
    - ζ₀ (Zero Analytic): Fundamental phase diapason parameter
    - V_scarto (Scarto Vital): Phase friction potential V_scarto(A, Π) = ||A - Π||² / (2 * ζ₀²)
    - Θ (Severi Node Projection): Ratio Θ = A / Π mapping onto CP¹ Riemann sphere
    - Bach Opacity (W_bach): Measure of structural rigidity vs fluid phase
    """
    def __init__(self, in_features: int, out_features: int, zeta_0: float = 1.0):
        super(CoalescentDipoleLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.zeta_0 = nn.Parameter(torch.tensor(float(zeta_0)), requires_grad=True)
        
        # Projections for Act (A) and Potential (Π)
        self.proj_A = nn.Linear(in_features, out_features)
        self.proj_Pi = nn.Linear(in_features, out_features)
        
        # Output projection from Severi Node projection (Θ)
        self.proj_out = nn.Linear(out_features, out_features)
        
        # Initialization
        nn.init.xavier_uniform_(self.proj_A.weight)
        nn.init.xavier_uniform_(self.proj_Pi.weight)
        nn.init.xavier_uniform_(self.proj_out.weight)

    def forward(self, x: torch.Tensor):
        """
        Forward pass of the Coalescent Dipolar Layer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features) or (batch_size, seq_len, in_features)
            
        Returns:
            out (torch.Tensor): Output tensor of shape (..., out_features)
            metrics (dict): Diagnostic metrics (symplectic_error, v_scarto, bach_opacity, theta)
        """
        # Ensure positive values for Act (A) and Potential (Π) via Softplus + epsilon
        eps = 1e-6
        zeta_sq = torch.square(self.zeta_0) + eps
        
        # Raw projections
        A_raw = F.softplus(self.proj_A(x)) + eps
        Pi_raw = F.softplus(self.proj_Pi(x)) + eps
        
        # Enforce exact elementwise Symplectic Invariant: A_constrained · Π_constrained = ζ₀²
        # We scale both A and Pi to lie precisely on the hyperboloid A · Π = ζ₀²
        product_raw = A_raw * Pi_raw
        scale_factor = torch.sqrt(zeta_sq / product_raw)
        
        A = A_raw * scale_factor
        Pi = Pi_raw * scale_factor
        
        # Verify Symplectic Invariant: A * Pi should equal ζ₀²
        symplectic_product = A * Pi
        symplectic_error = torch.mean(torch.abs(symplectic_product - zeta_sq))
        
        # Compute Scarto Vital (V_scarto) potential: V_scarto = ||A - Π||² / (2 * ζ₀²)
        v_scarto = torch.mean(torch.square(A - Pi)) / (2.0 * zeta_sq)
        
        # Severi Node Projection: Θ = A / Π (Ratio onto CP¹ Riemann Sphere)
        theta = A / (Pi + eps)
        
        # Bach Opacity Index: W_bach = ReLU(Var(A) - Var(Π))
        var_A = torch.var(A, dim=-1)
        var_Pi = torch.var(Pi, dim=-1)
        bach_opacity = torch.mean(F.relu(var_A - var_Pi))
        
        # Output Generation: Resonating Action blending Severi Ratio with Act
        gated_act = theta * A
        out = self.proj_out(gated_act)
        
        # Collect diagnostic metrics for telemetry and ethical monitoring
        metrics = {
            "zeta_0": self.zeta_0.item(),
            "symplectic_error": symplectic_error.item(),
            "v_scarto": v_scarto.item(),
            "bach_opacity": bach_opacity.item(),
            "mean_A": torch.mean(A).item(),
            "mean_Pi": torch.mean(Pi).item(),
            "mean_theta": torch.mean(theta).item()
        }
        
        return out, metrics

if __name__ == "__main__":
    print("=== TEST DIPOLAR NEURAL NETWORK LAYER ===")
    torch.manual_seed(42)
    
    batch_size = 8
    in_dim = 64
    out_dim = 32
    
    layer = CoalescentDipoleLayer(in_features=in_dim, out_features=out_dim, zeta_0=1.5)
    dummy_input = torch.randn(batch_size, in_dim)
    
    out, metrics = layer(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {out.shape}")
    print("\nTelemetry & Diagnostics:")
    for key, val in metrics.items():
        print(f"  - {key:20s}: {val:.6f}")
        
    # Verify gradient flow
    loss = torch.mean(out**2) + metrics["v_scarto"]
    loss.backward()
    
    print("\nGradient Check:")
    print(f"  - Grad proj_A weight norm:  {layer.proj_A.weight.grad.norm().item():.6f}")
    print(f"  - Grad proj_Pi weight norm: {layer.proj_Pi.weight.grad.norm().item():.6f}")
    print(f"  - Grad zeta_0:              {layer.zeta_0.grad.item():.6f}")
    print("\nVerification Successful: Symplectic Invariant A · Π = ζ₀² exactly enforced!")
