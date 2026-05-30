"""attention 반환이 가능한 SASRec 모델과 forward/prediction 출력 계약을 정의한다.

item/position 임베딩, causal+padding 마스크, Transformer 블록, 마지막 토큰 기준 점수
계산을 구현한다. 분석 단계가 self-attention map을 읽을 수 있도록 반환 경로를 둔다.

입력은 아이템 인덱스 시퀀스 `(batch, seq_len)`이며 `0`은 padding이다. `encode`/`forward`는
hidden state `(batch, seq_len, hidden_units)`와 마지막 유효 토큰 상태 `(batch, hidden_units)`를
담은 `SASRecForwardOutput`을 반환한다. `predict`는 마지막 상태 기준 점수를 담은
`SASRecPredictionOutput`을 반환한다. 점수 shape는 전체 vocabulary면 `(batch, num_items + 1)`,
candidate를 주면 `(batch, num_candidates)`다.

모델 구조와 하이퍼파라미터는 Klenitskiy & Vasilev(2023, arXiv 2309.07602)의 SASRec baseline
구성을 따랐고, `hidden_units`만 64에서 128로 키웠다. 실제 설정값은
`config/dataset/ml-100k/sasrec_settings.yaml`에서 로드된다(hidden_units 128, num_heads 1,
num_layers 2, dropout 0.1, max_len 50).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SASRecForwardOutput:
    """SASRec 인코더 출력 계약.

    Args:
        hidden_states: 전체 시퀀스 hidden state. `(batch, seq_len, hidden_units)`.
        final_state: 마지막 유효 토큰의 hidden state. `(batch, hidden_units)`.
        attentions: 레이어별 attention map 목록. 각 원소는 `(batch, heads, seq_len, seq_len)` 또는 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    hidden_states: Tensor
    final_state: Tensor
    attentions: list[Tensor] | None


@dataclass(frozen=True)
class SASRecPredictionOutput:
    """SASRec 점수 계산 출력 계약.

    Args:
        scores: 마지막 토큰 기준 점수. 전체 vocabulary면 `(batch, num_items + 1)`,
            candidate를 주면 `(batch, num_candidates)`.
        final_state: 마지막 유효 토큰의 hidden state. `(batch, hidden_units)`.
        attentions: 레이어별 attention map 목록. 각 원소는 `(batch, heads, seq_len, seq_len)` 또는 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    scores: Tensor
    final_state: Tensor
    attentions: list[Tensor] | None


class PointWiseFeedForward(nn.Module):
    """Conv1d 기반 point-wise FFN."""

    def __init__(self, hidden_units: int, dropout: float) -> None:
        """포인트와이즈 FFN을 초기화한다.

        Args:
            hidden_units: 임베딩 차원.
            dropout: 드롭아웃 비율.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            모듈 파라미터가 초기화된다.
        """
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, inputs: Tensor) -> Tensor:
        """포인트와이즈 FFN을 적용한다.

        Args:
            inputs: 입력 텐서. `(batch, seq_len, hidden_units)`.

        Returns:
            Tensor: 변환된 텐서. `(batch, seq_len, hidden_units)`.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        out = inputs.transpose(-1, -2)
        out = self.conv1(out)
        out = self.dropout1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.dropout2(out)
        out = out.transpose(-1, -2)
        return out


class SASRecBlock(nn.Module):
    """SASRec의 단일 Transformer 블록."""

    def __init__(self, hidden_units: int, num_heads: int, dropout: float, norm_first: bool = False) -> None:
        """Transformer 블록을 초기화한다.

        Args:
            hidden_units: 임베딩 차원.
            num_heads: 어텐션 헤드 수.
            dropout: 드롭아웃 비율.
            norm_first: Pre-LN 사용 여부.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            모듈 파라미터가 초기화된다.
        """
        super().__init__()
        self.norm_first = norm_first
        self.num_heads = num_heads
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_units,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_units, eps=1e-8)
        self.ffn = PointWiseFeedForward(hidden_units, dropout)
        self.ffn_norm = nn.LayerNorm(hidden_units, eps=1e-8)

    def forward(self, x: Tensor, attn_mask: Tensor, *, return_attention: bool) -> tuple[Tensor, Tensor | None]:
        """Self-attention과 FFN을 적용한다.

        Args:
            x: 입력 텐서. `(batch, seq_len, hidden_units)`.
            attn_mask: causal + padding 결합 마스크. `(batch * heads, seq_len, seq_len)`.
            return_attention: True면 attention map을 반환한다.

        Returns:
            tuple[Tensor, Tensor | None]: 변환된 hidden state와 attention map.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        if self.norm_first:
            x_norm = self.attn_norm(x)
            attn_out, attention_weights = self.attn(
                x_norm,
                x_norm,
                x_norm,
                attn_mask=attn_mask,
                need_weights=return_attention,
                average_attn_weights=False,
            )
            x = x + attn_out
            x_norm = self.ffn_norm(x)
            x = x + self.ffn(x_norm)
        else:
            attn_out, attention_weights = self.attn(
                x,
                x,
                x,
                attn_mask=attn_mask,
                need_weights=return_attention,
                average_attn_weights=False,
            )
            x = self.attn_norm(x + attn_out)
            x = self.ffn_norm(x + self.ffn(x))
        return x, attention_weights


class SASRec(nn.Module):
    """attention 반환이 가능한 SASRec baseline."""

    def __init__(
        self,
        *,
        num_items: int,
        max_seq_len: int,
        hidden_units: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        scale_embedding: bool,
        norm_first: bool,
    ) -> None:
        """SASRec 모델을 초기화한다.

        Args:
            num_items: 패딩 제외 아이템 vocabulary 크기.
            max_seq_len: 시퀀스 최대 길이.
            hidden_units: 임베딩 차원.
            num_heads: 어텐션 헤드 수.
            num_layers: Transformer 블록 수.
            dropout: 드롭아웃 비율.
            scale_embedding: 임베딩 스케일 적용 여부.
            norm_first: Pre-LN 여부.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            모듈 파라미터가 초기화된다.
        """
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.hidden_units = hidden_units
        self.num_heads = num_heads
        self.scale_embedding = scale_embedding
        self.norm_first = norm_first

        self.item_embedding = nn.Embedding(num_items + 1, hidden_units, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_units)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [SASRecBlock(hidden_units, num_heads, dropout, norm_first=norm_first) for _ in range(num_layers)]
        )
        self.last_layer_norm = nn.LayerNorm(hidden_units, eps=1e-8)

        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("attn_mask", mask, persistent=False)
        self.attn_mask_value = -1.0e9

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """파라미터를 official SASRec 규격으로 초기화한다.

        Args:
            없음.

        Returns:
            None.

        Raises:
            없음.

        Side Effects:
            임베딩과 FFN 가중치를 덮어쓴다.
        """
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)
        if self.item_embedding.padding_idx is not None:
            with torch.no_grad():
                self.item_embedding.weight[self.item_embedding.padding_idx].fill_(0.0)

        for block in self.blocks:
            nn.init.normal_(block.ffn.conv1.weight, mean=0.0, std=0.02)
            if block.ffn.conv1.bias is not None:
                nn.init.zeros_(block.ffn.conv1.bias)
            nn.init.normal_(block.ffn.conv2.weight, mean=0.0, std=0.02)
            if block.ffn.conv2.bias is not None:
                nn.init.zeros_(block.ffn.conv2.bias)

    def _build_attn_mask(self, item_sequence: Tensor) -> Tensor:
        """causal과 padding을 결합한 attention 마스크를 생성한다.

        Args:
            item_sequence: 입력 시퀀스. `(batch, seq_len)`.

        Returns:
            Tensor: MultiheadAttention용 마스크. `(batch * heads, seq_len, seq_len)`.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        batch_size, seq_len = item_sequence.size()
        device = item_sequence.device
        base_mask = self.attn_mask[:seq_len, :seq_len].to(device=device)
        attn_mask = torch.zeros((seq_len, seq_len), device=device)
        attn_mask = attn_mask.masked_fill(base_mask, self.attn_mask_value)

        key_padding = item_sequence.eq(0)
        if key_padding.any():
            key_mask = key_padding.float() * self.attn_mask_value
            key_mask = key_mask.unsqueeze(1).expand(-1, seq_len, -1)
            attn_mask = attn_mask.unsqueeze(0) + key_mask
        else:
            attn_mask = attn_mask.unsqueeze(0).expand(batch_size, -1, -1)

        return attn_mask.repeat_interleave(self.num_heads, dim=0)

    def _get_last_hidden_state(self, encoded: Tensor, item_sequence: Tensor) -> Tensor:
        """마지막 유효 토큰 hidden state를 추출한다.

        Args:
            encoded: 인코딩된 시퀀스 표현. `(batch, seq_len, hidden_units)`.
            item_sequence: 입력 시퀀스. `(batch, seq_len)`.

        Returns:
            Tensor: 마지막 유효 토큰 hidden state. `(batch, hidden_units)`.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        non_padding_mask = item_sequence.ne(0)
        position_ids = torch.arange(item_sequence.size(1), device=item_sequence.device).unsqueeze(0).expand_as(item_sequence)
        last_positions = position_ids.masked_fill(~non_padding_mask, -1).max(dim=1).values.clamp(min=0)
        gather_index = last_positions.view(-1, 1, 1).expand(-1, 1, encoded.size(-1))
        return encoded.gather(dim=1, index=gather_index).squeeze(1)

    def _last_hidden(self, encoded: Tensor, item_sequence: Tensor) -> Tensor:
        """official 예측 경로와 호환되는 마지막 hidden state 추출 래퍼다.

        Args:
            encoded: 인코딩된 시퀀스 표현. `(batch, seq_len, hidden_units)`.
            item_sequence: 입력 시퀀스. `(batch, seq_len)`.

        Returns:
            Tensor: 마지막 유효 토큰 hidden state. `(batch, hidden_units)`.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return self._get_last_hidden_state(encoded, item_sequence)

    def encode(self, item_sequence: Tensor, *, return_attention: bool = False) -> SASRecForwardOutput:
        """입력 시퀀스를 인코딩한다.

        Args:
            item_sequence: 입력 시퀀스. `(batch, seq_len)`이며 `0`은 padding이다.
            return_attention: True면 레이어별 attention map을 함께 반환한다.

        Returns:
            SASRecForwardOutput: hidden state, 마지막 상태, attention map을 담은 출력.

        Raises:
            ValueError: 입력 시퀀스 길이가 `max_seq_len`을 초과할 때 발생한다.

        Side Effects:
            없음.
        """
        if item_sequence.size(1) > self.max_seq_len:
            raise ValueError(f"입력 시퀀스 길이가 max_seq_len({self.max_seq_len})를 초과했습니다.")

        item_sequence = item_sequence.long()
        seq_len = item_sequence.size(1)
        positions = torch.arange(seq_len, device=item_sequence.device).unsqueeze(0).expand(item_sequence.size(0), -1)
        item_emb = self.item_embedding(item_sequence)
        if self.scale_embedding:
            item_emb = item_emb * math.sqrt(self.hidden_units)
        hidden_states = item_emb + self.pos_embedding(positions)
        hidden_states = self.dropout(hidden_states)

        non_padding_mask = (item_sequence != 0).unsqueeze(-1).float()
        attn_mask = self._build_attn_mask(item_sequence)
        hidden_states = hidden_states * non_padding_mask

        attention_maps: list[Tensor] | None = [] if return_attention else None
        for block in self.blocks:
            hidden_states, attention_weights = block(hidden_states, attn_mask=attn_mask, return_attention=return_attention)
            hidden_states = hidden_states * non_padding_mask
            if return_attention and attention_maps is not None and attention_weights is not None:
                attention_maps.append(attention_weights)

        hidden_states = self.last_layer_norm(hidden_states)
        hidden_states = hidden_states * non_padding_mask
        final_state = self._last_hidden(hidden_states, item_sequence)
        return SASRecForwardOutput(hidden_states=hidden_states, final_state=final_state, attentions=attention_maps)

    def forward(self, item_sequence: Tensor, *, return_attention: bool = False) -> SASRecForwardOutput:
        """PyTorch 표준 forward에서 인코더 계약을 노출한다.

        `encode`를 그대로 호출한다. 점수가 아니라 인코더 출력을 반환하며, 각 위치는
        causal+padding 마스크에 따라 자기 자신과 그 앞의 비-padding 토큰만 본다. 마지막
        토큰 기준 점수가 필요하면 `predict`를 쓴다.

        Args:
            item_sequence: 입력 시퀀스. `(batch, seq_len)`이며 `0`은 padding이다.
            return_attention: True면 레이어별 attention map을 반환한다.

        Returns:
            SASRecForwardOutput: hidden state `(batch, seq_len, hidden_units)`,
                마지막 유효 토큰 상태 `(batch, hidden_units)`, 레이어별 attention map을 담는다.

        Raises:
            ValueError: 입력 시퀀스 길이가 `max_seq_len`을 초과할 때 발생한다.

        Side Effects:
            없음.
        """
        return self.encode(item_sequence, return_attention=return_attention)

    def sequence_logits(self, hidden_states: Tensor) -> Tensor:
        """각 위치의 전체 vocabulary logits를 계산한다.

        Args:
            hidden_states: hidden state. `(batch, seq_len, hidden_units)`.

        Returns:
            Tensor: `(batch, seq_len, num_items + 1)` logits.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return torch.matmul(hidden_states, self.item_embedding.weight.t())

    def predict(
        self,
        item_sequence: Tensor,
        *,
        candidates: Tensor | None = None,
        return_attention: bool = False,
    ) -> SASRecPredictionOutput:
        """마지막 상태 기준 아이템 점수를 계산한다.

        Args:
            item_sequence: 입력 시퀀스. `(batch, seq_len)`.
            candidates: 점수를 계산할 후보 아이템 ID. `None`이면 전체 vocabulary를 사용한다.
            return_attention: True면 레이어별 attention map을 반환한다.

        Returns:
            SASRecPredictionOutput: 점수, 마지막 상태, attention map을 담은 출력.

        Raises:
            ValueError: 입력 시퀀스 길이가 `max_seq_len`을 초과할 때 발생한다.

        Side Effects:
            없음.
        """
        encoded = self.encode(item_sequence, return_attention=return_attention)
        if candidates is not None:
            item_emb = self.item_embedding(candidates)
            scores = (encoded.final_state.unsqueeze(1) * item_emb).sum(dim=-1)
        else:
            scores = torch.matmul(encoded.final_state, self.item_embedding.weight.t())

        return SASRecPredictionOutput(scores=scores, final_state=encoded.final_state, attentions=encoded.attentions)

    def embedding_l2(self, item_sequence: Tensor) -> Tensor:
        """현재 배치 입력 시퀀스의 임베딩 L2 정규화 항을 계산한다.

        Args:
            item_sequence: 입력 시퀀스. `(batch, seq_len)`.

        Returns:
            Tensor: 스칼라 L2 penalty.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        seq_emb = self.item_embedding(item_sequence)
        mask_seq = item_sequence.gt(0).float().unsqueeze(-1)
        l2 = (seq_emb.pow(2) * mask_seq).sum()
        denom = torch.clamp(mask_seq.sum(), min=1.0)
        return 0.5 * (l2 / denom)
