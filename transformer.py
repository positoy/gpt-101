"""
Transformer 모델 구현 (from scratch)
====================================

"Attention Is All You Need" (Vaswani et al., 2017) 논문을 기반으로 한
Transformer 아키텍처의 기본 구현입니다.

핵심 구성 요소:
1. Scaled Dot-Product Attention
2. Multi-Head Attention
3. Position-wise Feed-Forward Networks
4. Positional Encoding
5. Encoder & Decoder Layers
6. Full Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# 1. Scaled Dot-Product Attention
# =============================================================================
def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Scaled Dot-Product Attention 계산
    
    Attention(Q, K, V) = softmax(QK^T / √d_k) V
    
    Args:
        query: (batch, heads, seq_len, d_k)
        key: (batch, heads, seq_len, d_k)
        value: (batch, heads, seq_len, d_v)
        mask: 마스킹할 위치 (True인 곳은 -inf로 처리)
    
    Returns:
        attention output, attention weights
    """
    d_k = query.size(-1)
    
    # QK^T / √d_k
    # (batch, heads, seq_len, d_k) @ (batch, heads, d_k, seq_len) 
    # -> (batch, heads, seq_len, seq_len)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    # 마스킹 적용 (미래 토큰 또는 패딩 토큰 무시)
    if mask is not None:
        scores = scores.masked_fill(mask == True, float('-inf'))
    
    # Softmax로 attention 가중치 계산
    attention_weights = F.softmax(scores, dim=-1)
    
    # 가중치와 Value 곱하기
    # (batch, heads, seq_len, seq_len) @ (batch, heads, seq_len, d_v)
    # -> (batch, heads, seq_len, d_v)
    output = torch.matmul(attention_weights, value)
    
    return output, attention_weights


# =============================================================================
# 2. Multi-Head Attention
# =============================================================================
class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention 레이어
    
    여러 개의 attention head를 병렬로 실행하여
    다양한 관점에서 정보를 수집합니다.
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
    """
    
    def __init__(self, d_model, num_heads):
        """
        Args:
            d_model: 모델의 차원 (예: 512)
            num_heads: attention head의 수 (예: 8)
        """
        super().__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 각 head의 차원
        
        # Q, K, V를 위한 선형 변환
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # 출력을 위한 선형 변환
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch, seq_len, d_model)
            key: (batch, seq_len, d_model)
            value: (batch, seq_len, d_model)
            mask: attention mask
        
        Returns:
            output: (batch, seq_len, d_model)
            attention_weights: (batch, num_heads, seq_len, seq_len)
        """
        batch_size = query.size(0)
        
        # 1. 선형 변환 적용
        Q = self.W_q(query)  # (batch, seq_len, d_model)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # 2. 여러 head로 분할 (reshape)
        # (batch, seq_len, d_model) -> (batch, seq_len, num_heads, d_k)
        # -> (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 3. Scaled Dot-Product Attention 적용
        attention_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # 4. Head들을 다시 concat
        # (batch, num_heads, seq_len, d_k) -> (batch, seq_len, num_heads, d_k)
        # -> (batch, seq_len, d_model)
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(batch_size, -1, self.d_model)
        
        # 5. 최종 선형 변환
        output = self.W_o(attention_output)
        
        return output, attention_weights


# =============================================================================
# 3. Position-wise Feed-Forward Network
# =============================================================================
class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    
    각 위치에 독립적으로 적용되는 2층 fully connected network입니다.
    일반적으로 내부 차원(d_ff)은 d_model의 4배입니다.
    """
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Args:
            d_model: 입력/출력 차원 (예: 512)
            d_ff: 내부 차원 (예: 2048)
            dropout: dropout 비율
        """
        super().__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        
        Returns:
            output: (batch, seq_len, d_model)
        """
        # ReLU 활성화 함수 사용
        x = self.dropout(F.relu(self.linear1(x)))
        x = self.linear2(x)
        return x


# =============================================================================
# 4. Positional Encoding
# =============================================================================
class PositionalEncoding(nn.Module):
    """
    Positional Encoding
    
    Transformer는 순환 구조가 없으므로, 위치 정보를 주입해야 합니다.
    sin/cos 함수를 사용하여 위치 정보를 인코딩합니다.
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model, max_seq_len=5000, dropout=0.1):
        """
        Args:
            d_model: 모델의 차원
            max_seq_len: 최대 시퀀스 길이
            dropout: dropout 비율
        """
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        # Positional Encoding 행렬 생성
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # div_term = 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # 짝수 인덱스에는 sin, 홀수 인덱스에는 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # (1, max_seq_len, d_model) 형태로 저장
        pe = pe.unsqueeze(0)
        
        # 학습되지 않는 버퍼로 등록
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model) - 임베딩된 입력
        
        Returns:
            output: (batch, seq_len, d_model) - 위치 정보가 추가된 출력
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


# =============================================================================
# 5. Encoder Layer
# =============================================================================
class EncoderLayer(nn.Module):
    """
    Transformer Encoder Layer
    
    구성:
    1. Multi-Head Self-Attention
    2. Add & Norm (Residual Connection + Layer Normalization)
    3. Position-wise Feed-Forward
    4. Add & Norm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x, src_mask=None):
        """
        Args:
            x: (batch, seq_len, d_model)
            src_mask: 소스 마스크 (패딩 마스크)
        
        Returns:
            output: (batch, seq_len, d_model)
        """
        # 1. Self-Attention + Residual + Norm
        attention_output, _ = self.self_attention(x, x, x, src_mask)
        x = self.norm1(x + self.dropout1(attention_output))
        
        # 2. Feed-Forward + Residual + Norm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        return x


# =============================================================================
# 6. Decoder Layer
# =============================================================================
class DecoderLayer(nn.Module):
    """
    Transformer Decoder Layer
    
    구성:
    1. Masked Multi-Head Self-Attention (미래 토큰 마스킹)
    2. Add & Norm
    3. Multi-Head Cross-Attention (Encoder 출력과 attention)
    4. Add & Norm
    5. Position-wise Feed-Forward
    6. Add & Norm
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: (batch, tgt_seq_len, d_model) - Decoder 입력
            encoder_output: (batch, src_seq_len, d_model) - Encoder 출력
            src_mask: 소스 마스크 (패딩 마스크)
            tgt_mask: 타겟 마스크 (미래 토큰 마스킹 + 패딩 마스크)
        
        Returns:
            output: (batch, tgt_seq_len, d_model)
        """
        # 1. Masked Self-Attention + Residual + Norm
        self_attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_output))
        
        # 2. Cross-Attention + Residual + Norm
        # Query는 Decoder에서, Key/Value는 Encoder에서
        cross_attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # 3. Feed-Forward + Residual + Norm
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x


# =============================================================================
# 7. Full Transformer
# =============================================================================
class Transformer(nn.Module):
    """
    Full Transformer Model
    
    구성:
    - Encoder: N개의 Encoder Layer 스택
    - Decoder: N개의 Decoder Layer 스택
    - 입력/출력 임베딩
    - Positional Encoding
    - 최종 선형 변환
    """
    
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        num_heads=8,
        num_layers=6,
        d_ff=2048,
        max_seq_len=5000,
        dropout=0.1
    ):
        """
        Args:
            src_vocab_size: 소스 어휘 크기
            tgt_vocab_size: 타겟 어휘 크기
            d_model: 모델 차원 (논문에서는 512)
            num_heads: attention head 수 (논문에서는 8)
            num_layers: encoder/decoder 레이어 수 (논문에서는 6)
            d_ff: feed-forward 내부 차원 (논문에서는 2048)
            max_seq_len: 최대 시퀀스 길이
            dropout: dropout 비율
        """
        super().__init__()
        
        self.d_model = d_model
        
        # 임베딩 레이어
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # Positional Encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Encoder 스택
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Decoder 스택
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 최종 선형 변환 (output projection)
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        # 가중치 초기화
        self._init_weights()
    
    def _init_weights(self):
        """가중치 초기화"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def generate_square_subsequent_mask(self, size):
        """
        Decoder의 미래 토큰 마스킹을 위한 상삼각 마스크 생성
        
        예: size=4일 때
        [[False, True,  True,  True ],
         [False, False, True,  True ],
         [False, False, False, True ],
         [False, False, False, False]]
        """
        mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
        return mask
    
    def encode(self, src, src_mask=None):
        """
        Encoder forward pass
        
        Args:
            src: (batch, src_seq_len) - 소스 토큰 인덱스
            src_mask: 소스 패딩 마스크
        
        Returns:
            encoder_output: (batch, src_seq_len, d_model)
        """
        # 임베딩 + 스케일링 + Positional Encoding
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        
        # Encoder 레이어들 통과
        for encoder_layer in self.encoder_layers:
            x = encoder_layer(x, src_mask)
        
        return x
    
    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        Decoder forward pass
        
        Args:
            tgt: (batch, tgt_seq_len) - 타겟 토큰 인덱스
            encoder_output: (batch, src_seq_len, d_model) - Encoder 출력
            src_mask: 소스 패딩 마스크
            tgt_mask: 타겟 마스크 (미래 토큰 마스킹)
        
        Returns:
            decoder_output: (batch, tgt_seq_len, d_model)
        """
        # 임베딩 + 스케일링 + Positional Encoding
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        
        # Decoder 레이어들 통과
        for decoder_layer in self.decoder_layers:
            x = decoder_layer(x, encoder_output, src_mask, tgt_mask)
        
        return x
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Full Transformer forward pass
        
        Args:
            src: (batch, src_seq_len) - 소스 토큰 인덱스
            tgt: (batch, tgt_seq_len) - 타겟 토큰 인덱스
            src_mask: 소스 패딩 마스크
            tgt_mask: 타겟 마스크
        
        Returns:
            output: (batch, tgt_seq_len, tgt_vocab_size) - 로짓
        """
        # 타겟 마스크가 없으면 자동 생성
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1))
            tgt_mask = tgt_mask.to(tgt.device)
        
        # Encoder
        encoder_output = self.encode(src, src_mask)
        
        # Decoder
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        
        # Output projection
        output = self.fc_out(decoder_output)
        
        return output


# =============================================================================
# 모델 테스트 및 시각화 헬퍼
# =============================================================================
def count_parameters(model):
    """모델의 학습 가능한 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model):
    """모델 구조 요약 출력"""
    print("=" * 60)
    print("Transformer Model Summary")
    print("=" * 60)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print("-" * 60)
    print(model)
    print("=" * 60)


# =============================================================================
# 메인 실행
# =============================================================================
if __name__ == "__main__":
    # 하이퍼파라미터 설정
    SRC_VOCAB_SIZE = 10000  # 소스 어휘 크기
    TGT_VOCAB_SIZE = 10000  # 타겟 어휘 크기
    D_MODEL = 512           # 모델 차원
    NUM_HEADS = 8           # attention head 수
    NUM_LAYERS = 6          # encoder/decoder 레이어 수
    D_FF = 2048             # feed-forward 내부 차원
    MAX_SEQ_LEN = 100       # 최대 시퀀스 길이
    DROPOUT = 0.1           # dropout 비율
    
    # 모델 생성
    model = Transformer(
        src_vocab_size=SRC_VOCAB_SIZE,
        tgt_vocab_size=TGT_VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        max_seq_len=MAX_SEQ_LEN,
        dropout=DROPOUT
    )
    
    print_model_summary(model)
    
    # 테스트 데이터
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    
    # 랜덤 입력 생성
    src = torch.randint(0, SRC_VOCAB_SIZE, (batch_size, src_seq_len))
    tgt = torch.randint(0, TGT_VOCAB_SIZE, (batch_size, tgt_seq_len))
    
    print(f"\nInput shapes:")
    print(f"  Source: {src.shape}")
    print(f"  Target: {tgt.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(src, tgt)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"  Expected: (batch={batch_size}, tgt_seq_len={tgt_seq_len}, vocab={TGT_VOCAB_SIZE})")
    
    print("\n✅ Transformer 모델이 성공적으로 작동합니다!")

