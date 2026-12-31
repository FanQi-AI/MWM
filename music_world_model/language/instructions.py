"""Bounded offline English/Chinese instruction grammar for local goals."""

from dataclasses import dataclass
import re

from ..action_interface import INSTRUMENT_NAMES
from ..planning.goal import goal_from_spec


@dataclass(frozen=True)
class InstructionProgram:
    spec: dict
    original: str
    progressive: bool = False

    def goal(self, state, *, phrase_index=0, phrases=1):
        if phrases < 1 or not 0 <= phrase_index < phrases:
            raise ValueError("Invalid instruction phrase position")
        spec = dict(self.spec)
        if self.progressive:
            if "density_delta" in spec:
                spec["density_delta"] *= (phrase_index + 1) / phrases
            if "tempo_delta_bpm" in spec:
                spec["tempo_delta_bpm"] *= (phrase_index + 1) / phrases
        return goal_from_spec(state, spec)


class InstructionEncoder:
    """Finite grammar; unsupported text fails explicitly and stays local."""

    def encode(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Instruction must be nonempty text")
        normalized = text.strip().lower().rstrip(".。!！")
        progressive = normalized.startswith(("gradually ", "逐渐"))
        if normalized.startswith("gradually "):
            normalized = normalized[len("gradually "):]
        elif normalized.startswith("逐渐"):
            normalized = normalized[len("逐渐"):]
        normalized = re.sub(r"[,，;；]\s*(同时|并且|并|and\b|while\b)\s*", " and ", normalized)
        clauses = re.split(r"\s*(?:,|，|;|；|\bwhile\b|\band\b|同时|并且|并)\s*", normalized)
        spec, instruments = {}, {}

        def put(key, value):
            if key in spec and spec[key] != value:
                raise ValueError(f"Conflicting instruction for {key}")
            spec[key] = value

        chinese = {"旋律": "melody", "贝斯": "bass", "和弦": "chords", "鼓": "drums", "伴奏": "accompaniment", "其他乐器": "other"}
        for clause in clauses:
            c = clause.strip()
            if not c:
                raise ValueError("Empty instruction clause")
            density = re.fullmatch(r"(increase|decrease) (?:the )?density(?: by ([0-9]+(?:\.[0-9]+)?))?", c)
            tempo = re.fullmatch(r"(increase|decrease) (?:the )?tempo by ([0-9]+(?:\.[0-9]+)?) bpm", c)
            instr = re.fullmatch(r"(add|remove|keep|retain) (melody|bass|chords|drums|accompaniment|other)(?: unchanged)?", c)
            cn_density = re.fullmatch(r"(增加|降低|减少)密度(?:([0-9]+(?:\.[0-9]+)?))?", c)
            cn_instr = re.fullmatch(r"(添加|移除|保持)(旋律|贝斯|和弦|鼓|伴奏|其他乐器)(?:不变)?", c)
            if density:
                put("density_delta", (1 if density[1] == "increase" else -1) * float(density[2] or .5))
            elif tempo:
                put("tempo_delta_bpm", (1 if tempo[1] == "increase" else -1) * float(tempo[2]))
            elif instr:
                instruments[instr[2]] = {"add": "add", "remove": "remove", "keep": "hold", "retain": "hold"}[instr[1]]
            elif cn_density:
                put("density_delta", (1 if cn_density[1] == "增加" else -1) * float(cn_density[2] or .5))
            elif cn_instr:
                instruments[chinese[cn_instr[2]]] = {"添加": "add", "移除": "remove", "保持": "hold"}[cn_instr[1]]
            elif c in ("make the next phrase denser", "make the music denser", "让下一乐句更密集"):
                put("density_delta", .5)
            elif c in ("make the next phrase sparser", "make the music sparser", "让下一乐句更稀疏"):
                put("density_delta", -.5)
            elif c in ("keep tempo stable", "keeping tempo stable", "keep tempo unchanged", "保持速度不变"):
                put("tempo_delta_bpm", 0.0)
            elif c in ("keep density unchanged", "keeping density unchanged", "保持密度不变"):
                put("density_delta", 0.0)
            elif c in ("keep instrumentation unchanged", "keeping instrumentation unchanged", "retain the current instrument set", "保持配器不变"):
                instruments.update(dict.fromkeys(INSTRUMENT_NAMES, "hold"))
            else:
                raise ValueError(f"Unsupported instruction clause: {clause!r}")
        if instruments:
            spec["instruments"] = instruments
        return InstructionProgram(spec, text, progressive)


def synthetic_instructions():
    return [
        {"instruction": "increase density by 0.5", "spec": {"density_delta": .5}, "split": "train"},
        {"instruction": "remove drums", "spec": {"instruments": {"drums": "remove"}}, "split": "train"},
        {"instruction": "增加密度0.5，同时移除鼓", "spec": {"density_delta": .5, "instruments": {"drums": "remove"}}, "split": "validation"},
    ]
