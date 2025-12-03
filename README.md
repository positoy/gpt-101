# GPT-101: Transformer 모델 이해하기

이 프로젝트는 "Attention Is All You Need" (Vaswani et al., 2017) 논문을 기반으로 한 **Transformer 아키텍처의 기본 구현**입니다.

## 📚 Transformer 핵심 개념

### 1. Self-Attention
입력 시퀀스의 각 위치가 다른 모든 위치와 어떻게 관련되는지 학습합니다.

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

### 2. Multi-Head Attention
여러 개의 attention을 병렬로 수행하여 다양한 관점에서 정보를 수집합니다.

### 3. Positional Encoding
순환 구조가 없는 Transformer에 위치 정보를 주입합니다.

### 4. Encoder-Decoder 구조
- **Encoder**: 입력을 처리하여 문맥 정보를 추출
- **Decoder**: Encoder 출력과 이전 출력을 바탕으로 다음 토큰 생성

## 🏗️ 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│                     TRANSFORMER                          │
├─────────────────────────┬───────────────────────────────┤
│       ENCODER           │         DECODER               │
├─────────────────────────┼───────────────────────────────┤
│                         │                               │
│  ┌─────────────────┐   │  ┌─────────────────┐          │
│  │ Encoder Layer   │×N │  │ Decoder Layer   │×N        │
│  ├─────────────────┤   │  ├─────────────────┤          │
│  │ Self-Attention  │   │  │ Masked Self-Att │          │
│  │ Add & Norm      │   │  │ Add & Norm      │          │
│  │ Feed-Forward    │   │  │ Cross-Attention │          │
│  │ Add & Norm      │   │  │ Add & Norm      │          │
│  └─────────────────┘   │  │ Feed-Forward    │          │
│                         │  │ Add & Norm      │          │
│  ┌─────────────────┐   │  └─────────────────┘          │
│  │ Positional Enc  │   │                               │
│  └─────────────────┘   │  ┌─────────────────┐          │
│                         │  │ Positional Enc  │          │
│  ┌─────────────────┐   │  └─────────────────┘          │
│  │ Input Embedding │   │                               │
│  └─────────────────┘   │  ┌─────────────────┐          │
│                         │  │ Output Embedding│          │
│         ↑               │  └─────────────────┘          │
│      Source             │           ↑                   │
│      Tokens             │        Target                 │
│                         │        Tokens                 │
└─────────────────────────┴───────────────────────────────┘
```

## 🚀 시작하기

### 설치

```bash
# 가상환경 생성 (선택)
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate  # Windows

# 의존성 설치
pip install -r requirements.txt
```

### 실행

```bash
# 기본 모델 테스트
python transformer.py

# 상세 예제 및 시각화
python example.py
```

## 📁 프로젝트 구조

```
gpt-101/
├── transformer.py      # Transformer 모델 구현
├── example.py          # 단계별 학습 예제
├── requirements.txt    # 의존성
└── README.md          # 문서
```

## 🔍 코드 구조

### `transformer.py`

| 클래스/함수 | 설명 |
|------------|------|
| `scaled_dot_product_attention()` | 기본 attention 연산 |
| `MultiHeadAttention` | 여러 head의 attention |
| `PositionwiseFeedForward` | 2층 FFN |
| `PositionalEncoding` | sin/cos 위치 인코딩 |
| `EncoderLayer` | Encoder 한 층 |
| `DecoderLayer` | Decoder 한 층 |
| `Transformer` | 전체 모델 |

### `example.py`

6가지 예제를 통한 단계별 학습:
1. Scaled Dot-Product Attention 기초
2. Causal Masking (Decoder용)
3. Multi-Head Attention
4. Positional Encoding 시각화
5. 전체 Transformer 모델
6. 학습 루프 데모

## 📊 하이퍼파라미터 (원본 논문)

| 파라미터 | Base Model | Big Model |
|---------|------------|-----------|
| d_model | 512 | 1024 |
| num_heads | 8 | 16 |
| num_layers | 6 | 6 |
| d_ff | 2048 | 4096 |
| dropout | 0.1 | 0.3 |

## 📖 참고 자료

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - 원본 논문
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - 시각적 설명
- [Annotated Transformer](https://nlp.seas.harvard.edu/2018/04/03/attention.html) - Harvard NLP

## 🎯 다음 단계

이 기본 구현을 이해한 후:

1. **BERT**: Encoder만 사용, 양방향 문맥
2. **GPT**: Decoder만 사용, 단방향 생성
3. **실제 학습**: WMT 데이터셋으로 번역 모델 학습
4. **개선**: Layer Normalization 위치, Rotary Positional Encoding 등

## 라이선스

MIT License

