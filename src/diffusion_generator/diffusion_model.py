"""
Discrete diffusion model for SMILES generation.
Implements a simple transformer-based denoising model inspired by DiGress.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    """Configuration for discrete diffusion model."""
    vocab_size: int = 512
    max_length: int = 96
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1
    pad_token_id: int = 0
    mask_token_id: int = 1


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TransformerDenoiser(nn.Module):
    """
    Transformer-based denoising model for discrete diffusion.
    Predicts the original token at each position given the noisy input.
    """
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        
        # Token embeddings
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_token_id
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(config.d_model, config.max_length)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # Transformer encoder (denoising)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        
        # Output projection
        self.output_proj = nn.Linear(config.d_model, config.vocab_size)
        
        # Timestep embedding
        self.time_embedding = nn.Embedding(config.max_length, config.d_model)
        
    def forward(
        self,
        noisy_tokens: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict original tokens from noisy input.
        
        Args:
            noisy_tokens: [batch_size, seq_len] - noisy token indices
            timestep: [batch_size] - diffusion timestep
            
        Returns:
            logits: [batch_size, seq_len, vocab_size] - predicted original tokens
        """
        # Embed tokens
        x = self.token_embedding(noisy_tokens)  # [B, L, D]
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Add timestep embedding (broadcast to all positions)
        t_emb = self.time_embedding(timestep)  # [B, D]
        x = x + t_emb.unsqueeze(1)  # [B, L, D]
        
        # Apply dropout
        x = self.dropout(x)
        
        # Transformer denoising
        # Create padding mask
        padding_mask = (noisy_tokens == self.config.pad_token_id)
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        
        # Project to vocabulary
        logits = self.output_proj(x)  # [B, L, vocab_size]
        
        return logits


class DiscreteDiffusion:
    """
    Discrete diffusion process for SMILES generation.
    Implements the forward (noising) and reverse (denoising) processes.
    """
    def __init__(
        self,
        model: TransformerDenoiser,
        config: DiffusionConfig,
        num_timesteps: int = 20,
        device: str = "cpu",
    ):
        self.model = model
        self.config = config
        self.num_timesteps = num_timesteps
        self.device = device
        
        # Move model to device
        self.model.to(device)
        
        # Precompute betas and alphas
        self.betas = self._cosine_beta_schedule(num_timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine beta schedule as proposed in the DDPM paper."""
        steps = torch.arange(timesteps + 1, dtype=torch.float32) / timesteps
        alphas_cumprod = torch.cos((steps + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward diffusion: add noise to the input.
        Replaces tokens with [MASK] token according to the noise schedule.
        
        Args:
            x_start: [batch_size, seq_len] - original tokens
            t: [batch_size] - timestep
            
        Returns:
            x_noisy: [batch_size, seq_len] - noisy tokens
        """
        batch_size, seq_len = x_start.shape
        
        # Get mask probability at timestep t
        mask_prob = self.alphas_cumprod[t].unsqueeze(-1)  # [B, 1]
        mask_prob = mask_prob.expand(-1, seq_len)  # [B, L]
        
        # Random mask
        mask = torch.rand(batch_size, seq_len, device=self.device) < mask_prob
        
        # Replace masked positions with [MASK] token
        x_noisy = x_start.clone()
        x_noisy[mask] = self.config.mask_token_id
        
        return x_noisy
    
    def p_predict(
        self,
        x_noisy: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict original tokens from noisy input using the denoising model.
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        return self.model(x_noisy, t)
    
    def p_sample(
        self,
        x_noisy: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        """
        Reverse diffusion: sample from the reverse distribution.
        Denoise one step.
        
        Args:
            x_noisy: [batch_size, seq_len] - noisy tokens at timestep t
            t: current timestep (int)
            
        Returns:
            x_prev: [batch_size, seq_len] - denoised tokens at timestep t-1
        """
        batch_size = x_noisy.shape[0]
        
        # Get model prediction
        t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
        logits = self.p_predict(x_noisy, t_tensor)  # [B, L, V]
        
        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Sample from the distribution
        x_prev = torch.multinomial(
            probs.reshape(-1, self.config.vocab_size),
            num_samples=1,
        ).reshape(batch_size, -1)  # [B, L]
        
        # For positions that are not masked, keep the original value
        mask = (x_noisy == self.config.mask_token_id)
        x_prev = torch.where(mask, x_prev, x_noisy)
        
        return x_prev
    
    def generate(
        self,
        num_candidates: int,
        max_length: int = 96,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate new SMILES by reverse diffusion from pure noise.
        
        Args:
            num_candidates: Number of candidates to generate
            max_length: Maximum SMILES length
            temperature: Sampling temperature
            
        Returns:
            generated: [num_candidates, max_length] - generated token indices
        """
        self.model.eval()
        
        with torch.no_grad():
            # Start from all [MASK] tokens
            x = torch.full(
                (num_candidates, max_length),
                self.config.mask_token_id,
                dtype=torch.long,
                device=self.device,
            )
            
            # Reverse diffusion loop
            for t in reversed(range(self.num_timesteps)):
                # Get model prediction
                t_tensor = torch.full((num_candidates,), t, device=self.device, dtype=torch.long)
                logits = self.p_predict(x, t_tensor)  # [B, L, V]

                # Apply temperature
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)

                # Sample a candidate token for every position
                sampled = torch.multinomial(
                    probs.reshape(-1, self.config.vocab_size),
                    num_samples=1,
                ).reshape(num_candidates, max_length)

                # Keep already-denoised tokens unchanged; only update MASK positions.
                # This preserves step-wise denoising semantics (consistent with p_sample).
                mask = (x == self.config.mask_token_id)
                x = torch.where(mask, sampled, x)

        return x
    
    def train_step(
        self,
        x_start: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """
        Single training step.
        
        Args:
            x_start: [batch_size, seq_len] - original tokens
            optimizer: PyTorch optimizer
            
        Returns:
            loss_value: float
        """
        self.model.train()
        
        batch_size = x_start.shape[0]
        
        # Sample random timesteps
        t = torch.randint(
            0, self.num_timesteps, (batch_size,), device=self.device
        )
        
        # Add noise
        x_noisy = self.q_sample(x_start, t)
        
        # Get model prediction
        logits = self.p_predict(x_noisy, t)  # [B, L, V]
        
        # Compute loss (cross-entropy)
        loss = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            x_start.reshape(-1),
            ignore_index=self.config.pad_token_id,
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        
        return loss.item()


def train_diffusion_model(
    smiles_list: list[str],
    num_timesteps: int = 20,
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device: str = "auto",
    checkpoint_dir: Optional[str] = None,
) -> DiscreteDiffusion:
    """
    Train a discrete diffusion model on SMILES data.
    
    Args:
        smiles_list: List of SMILES strings
        num_timesteps: Number of diffusion timesteps
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
        
    Returns:
        Trained DiscreteDiffusion object
    """
    # Determine device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Training on device: {device}")
    print(f"Dataset size: {len(smiles_list)}")
    
    # Build vocabulary
    charset = set()
    max_len = 0
    for s in smiles_list:
        charset.update(s)
        max_len = max(max_len, len(s))
    
    vocab = ["<PAD>", "<MASK>"] + sorted(charset)
    vocab_size = len(vocab)
    token_to_idx = {t: i for i, t in enumerate(vocab)}
    
    print(f"Vocab size: {vocab_size}")
    print(f"Max SMILES length: {max_len}")
    
    # Create config
    config = DiffusionConfig(
        vocab_size=vocab_size,
        max_length=max_len + 10,  # Add some padding
        d_model=256,
        n_heads=8,
        n_layers=6,
        dropout=0.1,
        pad_token_id=0,
        mask_token_id=1,
    )
    
    # Create model
    model = TransformerDenoiser(config)
    diffusion = DiscreteDiffusion(model, config, num_timesteps, device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01
    )
    
    # Training loop
    print("Starting training...")
    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        
        # Shuffle data
        indices = torch.randperm(len(smiles_list))
        
        for i in range(0, len(smiles_list), batch_size):
            batch_indices = indices[i:i + batch_size]
            batch_smiles = [smiles_list[idx] for idx in batch_indices]
            
            # Tokenize batch
            max_batch_len = max(len(s) for s in batch_smiles)
            batch_tokens = []
            for s in batch_smiles:
                tokens = [token_to_idx.get(c, 0) for c in s]
                tokens.extend([0] * (max_batch_len - len(tokens)))  # Pad
                batch_tokens.append(tokens[:max_batch_len])
            
            x_start = torch.tensor(batch_tokens, dtype=torch.long, device=device)
            
            # Training step
            loss = diffusion.train_step(x_start, optimizer)
            total_loss += loss
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        if checkpoint_dir and (epoch + 1) % 5 == 0:
            checkpoint_path = f"{checkpoint_dir}/checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
                "vocab": vocab,
                "token_to_idx": token_to_idx,
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
    
    print("Training completed!")
    
    # Save final model
    if checkpoint_dir:
        final_path = f"{checkpoint_dir}/final_model.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "vocab": vocab,
            "token_to_idx": token_to_idx,
            "config": config,
        }, final_path)
        print(f"Final model saved: {final_path}")
    
    return diffusion, vocab, token_to_idx


if __name__ == "__main__":
    # Test with dummy data
    print("Testing diffusion model...")
    
    # Create dummy SMILES data
    dummy_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CCN(CC)CCOC(=O)CCCCCCCC",  # Simple lipid
        "CCCCCCCCCCCCCCCC(=O)OCCN",  # Another lipid
    ]
    
    # Train model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    diffusion, vocab, token_to_idx = train_diffusion_model(
        dummy_smiles,
        num_timesteps=10,
        num_epochs=2,
        batch_size=2,
        device=device,
    )
    
    # Generate samples
    print("\nGenerating samples...")
    generated = diffusion.generate(num_candidates=5, max_length=50)
    print(f"Generated shape: {generated.shape}")
    print("Done!")
