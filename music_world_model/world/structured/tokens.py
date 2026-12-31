"""Independent hierarchical hierarchy projections and structural token identities."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .state import (PhraseState, SEGMENTS, GLOBAL_DIM, TRACKS, TRACK_DIM,
                    LOCAL_TOKENS, LOCAL_DIM)


class StructuredTokenizer(nn.Module):
    """Current phrase -> 220 tokens, ordered segment then G/T/Local.

    A singleton phrase axis preserves the established projection/addition order.
    There are no unused older-phrase embeddings or implicit flattened inputs.
    """

    def __init__(self, width=768):
        super().__init__()
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError("Tokenizer width must be a positive integer")
        self.width = width
        self.global_proj = nn.Linear(GLOBAL_DIM, width)
        self.track_proj = nn.Linear(TRACK_DIM, width)
        self.local_proj = nn.Linear(LOCAL_DIM, width)
        self.segment_embedding = nn.Embedding(SEGMENTS, width)
        self.track_embedding = nn.Embedding(TRACKS + 1, width)
        self.local_embedding = nn.Embedding(LOCAL_TOKENS + 1, width)
        self.type_embedding = nn.Embedding(3, width)
        for embedding in (self.segment_embedding, self.track_embedding,
                          self.local_embedding, self.type_embedding):
            nn.init.normal_(embedding.weight, std=.02)
        self.current_phrase_embedding = nn.Parameter(torch.zeros(width))
        self.history_type = nn.Parameter(torch.randn(width) * .02)
        memory = []
        for segment in range(SEGMENTS):
            memory.append((segment, 0, TRACKS, LOCAL_TOKENS))
            memory.extend((segment, 1, track, LOCAL_TOKENS) for track in range(TRACKS))
            memory.extend((segment, 2, track, slot) for track in range(TRACKS) for slot in range(LOCAL_TOKENS))
        for name, values in zip(("segment", "type", "track", "local"),
                                torch.tensor(memory, dtype=torch.long).T):
            self.register_buffer("memory_" + name, values)
        queries = [(segment, track, slot) for segment in range(SEGMENTS)
                   for track in range(TRACKS) for slot in range(LOCAL_TOKENS)]
        for name, values in zip(("segment", "track", "local"),
                                torch.tensor(queries, dtype=torch.long).T):
            self.register_buffer("query_" + name, values)

    def memory_identity(self) -> Tensor:
        return (self.segment_embedding(self.memory_segment)
                + self.type_embedding(self.memory_type)
                + self.track_embedding(self.memory_track)
                + self.local_embedding(self.memory_local))

    def forward(self, state: PhraseState) -> Tensor:
        if not isinstance(state, PhraseState):
            raise TypeError("StructuredTokenizer requires a PhraseState")
        state.validate()
        # Separate branch tensors retain their known axes throughout projection.
        # Legacy history slices are non-contiguous: Linear computes matmul then
        # adds bias. Separate structured branches can be contiguous and trigger
        # a fused bias kernel instead. Spell out the same operations so storage
        # layout cannot change FP32 rounding at the decoder's hard threshold.
        global_tokens = (torch.matmul(state.global_latent.squeeze(-2)[:, None], self.global_proj.weight.t())
                         + self.global_proj.bias).unsqueeze(-2)
        track_tokens = torch.matmul(state.track_latent[:, None], self.track_proj.weight.t()) + self.track_proj.bias
        local_tokens = torch.matmul(state.local_latent[:, None], self.local_proj.weight.t()) + self.local_proj.bias
        memory = torch.cat((global_tokens, track_tokens, local_tokens.flatten(-3, -2)), dim=-2).flatten(2, 3)
        memory = (memory + self.memory_identity()[None, None]
                  + self.current_phrase_embedding[None, None, None] + self.history_type)
        return memory.flatten(1, 2)

    def local_content_queries(self, state: PhraseState) -> Tensor:
        """The shared Local projector anchors each corresponding future query."""
        return self.local_proj(state.local_latent.reshape(state.batch_size, SEGMENTS * TRACKS * LOCAL_TOKENS, LOCAL_DIM))
