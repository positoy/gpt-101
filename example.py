"""
Transformer 모델 사용 예제
=========================

이 파일은 Transformer 모델의 각 구성 요소를
단계별로 이해할 수 있는 예제를 제공합니다.
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from transformer import (
    scaled_dot_product_attention,
    MultiHeadAttention,
    PositionalEncoding,
    Transformer
)


def visualize_attention(attention_weights, title="Attention Weights"):
    """Attention 가중치를 시각화합니다."""
    plt.figure(figsize=(8, 6))
    plt.imshow(attention_weights, cmap='viridis', aspect='auto')
    plt.colorbar(label='Attention Weight')
    plt.xlabel('Key Position')
    plt.ylabel('Query Position')
    plt.title(title)
    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=150)
    plt.close()
    print(f"📊 Attention 시각화가 'attention_visualization.png'에 저장되었습니다.")


def visualize_positional_encoding(d_model=64, max_len=100):
    """Positional Encoding을 시각화합니다."""
    pe = PositionalEncoding(d_model, max_len, dropout=0.0)
    
    # 더미 입력으로 positional encoding 추출
    dummy_input = torch.zeros(1, max_len, d_model)
    pe_values = pe(dummy_input)[0].detach().numpy()
    
    plt.figure(figsize=(12, 5))
    
    # 전체 positional encoding 시각화
    plt.subplot(1, 2, 1)
    plt.imshow(pe_values.T, cmap='RdBu', aspect='auto')
    plt.colorbar(label='Value')
    plt.xlabel('Position')
    plt.ylabel('Dimension')
    plt.title('Positional Encoding Matrix')
    
    # 몇 개 차원의 파형 시각화
    plt.subplot(1, 2, 2)
    positions = np.arange(max_len)
    for dim in [0, 1, 2, 3, 10, 20]:
        plt.plot(positions, pe_values[:, dim], label=f'dim {dim}', alpha=0.7)
    plt.xlabel('Position')
    plt.ylabel('Value')
    plt.title('Positional Encoding Waves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('positional_encoding.png', dpi=150)
    plt.close()
    print(f"📊 Positional Encoding 시각화가 'positional_encoding.png'에 저장되었습니다.")


def example_1_attention_basics():
    """
    예제 1: Scaled Dot-Product Attention의 기본 원리
    """
    print("\n" + "=" * 60)
    print("예제 1: Scaled Dot-Product Attention")
    print("=" * 60)
    
    # 간단한 예제: 4개의 토큰, 각각 8차원
    seq_len = 4
    d_k = 8
    
    # Query, Key, Value 생성 (보통 같은 입력에서 선형 변환으로 얻음)
    # 여기서는 이해를 위해 직접 생성
    query = torch.randn(1, 1, seq_len, d_k)  # (batch, heads, seq_len, d_k)
    key = torch.randn(1, 1, seq_len, d_k)
    value = torch.randn(1, 1, seq_len, d_k)
    
    print(f"\nQuery shape: {query.shape}")
    print(f"Key shape: {key.shape}")
    print(f"Value shape: {value.shape}")
    
    # Attention 계산
    output, attention_weights = scaled_dot_product_attention(query, key, value)
    
    print(f"\nAttention weights shape: {attention_weights.shape}")
    print(f"Output shape: {output.shape}")
    
    print("\nAttention weights (각 위치가 다른 위치에 얼마나 주목하는지):")
    print(attention_weights[0, 0].numpy().round(3))
    
    # Attention 가중치 시각화
    visualize_attention(
        attention_weights[0, 0].numpy(),
        title="Scaled Dot-Product Attention Weights"
    )
    
    return attention_weights


def example_2_causal_mask():
    """
    예제 2: Causal (Look-ahead) Mask
    미래 토큰을 보지 못하게 하는 마스킹
    """
    print("\n" + "=" * 60)
    print("예제 2: Causal Masking (Decoder에서 사용)")
    print("=" * 60)
    
    seq_len = 5
    d_k = 8
    
    query = torch.randn(1, 1, seq_len, d_k)
    key = torch.randn(1, 1, seq_len, d_k)
    value = torch.randn(1, 1, seq_len, d_k)
    
    # Causal mask: 상삼각 행렬 (미래 위치 = True = -inf로 마스킹)
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    
    print("\nCausal Mask (True = 마스킹됨, 주목할 수 없음):")
    print(causal_mask.int().numpy())
    
    # 마스킹된 attention 계산
    output, attention_weights = scaled_dot_product_attention(query, key, value, causal_mask)
    
    print("\nMasked Attention weights:")
    print(attention_weights[0, 0].numpy().round(3))
    print("\n→ 각 위치는 자신 이전의 위치에만 주목할 수 있습니다.")


def example_3_multihead_attention():
    """
    예제 3: Multi-Head Attention
    여러 관점에서 정보를 수집
    """
    print("\n" + "=" * 60)
    print("예제 3: Multi-Head Attention")
    print("=" * 60)
    
    d_model = 64
    num_heads = 8
    seq_len = 10
    batch_size = 2
    
    # Multi-Head Attention 레이어 생성
    mha = MultiHeadAttention(d_model, num_heads)
    
    print(f"\nModel dimension (d_model): {d_model}")
    print(f"Number of heads: {num_heads}")
    print(f"Dimension per head (d_k): {d_model // num_heads}")
    
    # 입력 생성
    x = torch.randn(batch_size, seq_len, d_model)
    print(f"\nInput shape: {x.shape}")
    
    # Self-attention (Query=Key=Value=x)
    output, attention_weights = mha(x, x, x)
    
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"  → (batch={batch_size}, heads={num_heads}, query_len={seq_len}, key_len={seq_len})")


def example_4_positional_encoding():
    """
    예제 4: Positional Encoding
    위치 정보를 임베딩에 추가
    """
    print("\n" + "=" * 60)
    print("예제 4: Positional Encoding")
    print("=" * 60)
    
    d_model = 64
    max_seq_len = 100
    
    pe = PositionalEncoding(d_model, max_seq_len, dropout=0.0)
    
    print(f"\nModel dimension: {d_model}")
    print(f"Max sequence length: {max_seq_len}")
    
    # Positional encoding 값 확인
    dummy = torch.zeros(1, 10, d_model)
    pe_output = pe(dummy)
    
    print(f"\nPosition 0의 처음 8개 값:")
    print(pe_output[0, 0, :8].numpy().round(4))
    
    print(f"\nPosition 1의 처음 8개 값:")
    print(pe_output[0, 1, :8].numpy().round(4))
    
    # 시각화
    visualize_positional_encoding(d_model=64, max_len=100)


def example_5_full_transformer():
    """
    예제 5: 전체 Transformer 모델
    """
    print("\n" + "=" * 60)
    print("예제 5: Full Transformer Model")
    print("=" * 60)
    
    # 작은 규모의 Transformer
    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        max_seq_len=50,
        dropout=0.1
    )
    
    # 파라미터 수 계산
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    # 입력 생성 (번역 task 시뮬레이션)
    batch_size = 4
    src_len = 20  # 원문 길이
    tgt_len = 15  # 번역문 길이
    
    src = torch.randint(0, 1000, (batch_size, src_len))  # 원문 토큰
    tgt = torch.randint(0, 1000, (batch_size, tgt_len))  # 번역문 토큰
    
    print(f"\nSource (원문) shape: {src.shape}")
    print(f"Target (번역문) shape: {tgt.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"  → (batch={batch_size}, tgt_len={tgt_len}, vocab={1000})")
    
    # 각 위치에서 가장 확률 높은 토큰
    predicted_tokens = output.argmax(dim=-1)
    print(f"\nPredicted tokens shape: {predicted_tokens.shape}")
    print(f"Sample predictions (첫 번째 배치):\n  {predicted_tokens[0].tolist()}")


def example_6_training_loop():
    """
    예제 6: 간단한 학습 루프 시연
    """
    print("\n" + "=" * 60)
    print("예제 6: Training Loop Demo")
    print("=" * 60)
    
    # 작은 모델 생성
    model = Transformer(
        src_vocab_size=100,
        tgt_vocab_size=100,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        dropout=0.1
    )
    
    # 손실 함수와 옵티마이저
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 0은 패딩 토큰
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 더미 데이터
    src = torch.randint(1, 100, (8, 10))  # batch=8, seq=10
    tgt = torch.randint(1, 100, (8, 12))  # batch=8, seq=12
    tgt_input = tgt[:, :-1]   # Decoder 입력: [:-1]
    tgt_output = tgt[:, 1:]   # 정답: [1:]
    
    print(f"Source shape: {src.shape}")
    print(f"Target input shape: {tgt_input.shape}")
    print(f"Target output shape: {tgt_output.shape}")
    
    # 학습 루프 (3 스텝만)
    model.train()
    losses = []
    
    print("\nTraining...")
    for step in range(5):
        optimizer.zero_grad()
        
        # Forward
        output = model(src, tgt_input)
        
        # 손실 계산 (reshape 필요)
        output_flat = output.reshape(-1, output.size(-1))
        tgt_flat = tgt_output.reshape(-1)
        loss = criterion(output_flat, tgt_flat)
        
        # Backward
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        print(f"  Step {step + 1}: Loss = {loss.item():.4f}")
    
    print(f"\n✅ Training demo 완료!")
    print(f"   손실 감소: {losses[0]:.4f} → {losses[-1]:.4f}")


def main():
    """메인 함수: 모든 예제 실행"""
    print("\n🚀 Transformer 모델 학습 예제를 시작합니다!")
    print("=" * 60)
    
    # 각 예제 실행
    example_1_attention_basics()
    example_2_causal_mask()
    example_3_multihead_attention()
    example_4_positional_encoding()
    example_5_full_transformer()
    example_6_training_loop()
    
    print("\n" + "=" * 60)
    print("🎉 모든 예제가 완료되었습니다!")
    print("=" * 60)
    print("\n다음 단계:")
    print("  1. attention_visualization.png - Attention 가중치 시각화")
    print("  2. positional_encoding.png - Positional Encoding 시각화")
    print("  3. transformer.py - 코드를 직접 읽어보세요!")


if __name__ == "__main__":
    main()

