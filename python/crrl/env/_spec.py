"""MIT deck contract from CR-Kata-v2 train_v2/contracts.py."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DeckSpecV2:
    """One complete 8-card deck configuration (matches `CrSimV2DeckSpec` in C-ABI)."""

    card_ids: tuple[int, ...]         # 8 unique base V2 card IDs in [1..124]
    slot_flags: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)  # 0=Basic, 1=Evo, 2=Hero
    tower_troop_idx: int = 0          # 0=Princess, 1=Cannon, 2=DaggerDuchess, 3=Chef
    card_level: int = 11
    king_level: int = 11
    is_modern: bool = False
    archetype_id: int = 0             # 0..7 archetype bucket for 2D-PFSP
    deck_id: str = ""
    avg_elixir: float = 0.0

    def to_c_fields(self) -> tuple[list[int], list[int], int, int, int, int]:
        return (
            [int(x) for x in self.card_ids],
            [int(x) for x in self.slot_flags],
            int(self.tower_troop_idx),
            int(self.card_level),
            int(self.king_level),
            1 if self.is_modern else 0,
        )
