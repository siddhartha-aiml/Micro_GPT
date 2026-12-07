"""Combinatorial & gold-anchored dataset generator for Corpus A, Corpus B, and eval probes.

Produces rich, non-explicit, deeply varied Asguard lore documents and persona-balanced
multi-turn dialogues suitable for from-scratch Micro-GPT training (~1.5M-2.5M tokens).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.data_pipeline.schema import DOC_TYPES, ERAS, MOODS, PERSONA_IDS
from src.data_pipeline.seed_bank import (
    ARMY_DETAILS,
    CORPUS_A_ENDINGS,
    CORPUS_A_MIDDLES,
    CORPUS_A_OPENINGS,
    COURTESAN_NAMES,
    GOLD_CORPUS_A,
    GOLD_CORPUS_B,
    MOOD_ADVERBS,
    MOOD_LECTER_ASIDES,
    MOOD_OPENERS,
    NOBLE_HOUSES,
    OBJECTS_AND_MOTIFS,
    PERSONA_META,
    PERSONA_TOPICS,
    PERSONA_TURN_BANKS,
    REGIONS,
    SEASONS_AND_WEATHER,
    SOLDIER_AND_CITIZEN_NAMES,
)

ERA_LABELS: dict[str, str] = {
    "siege_of_valen": "the Siege of Valen",
    "frostmarch_campaign": "the Frostmarch Campaign",
    "winter_court": "the Winter Court",
    "harvest_feast": "the Harvest Feast",
}

DOC_TYPE_CHARACTERS: dict[str, list[str]] = {
    "war_journal": ["lecter", "army_chief"],
    "chronicle": ["lecter", "wife", "advisor"],
    "royal_decree": ["lecter", "advisor", "citizen"],
    "letter": ["lecter", "mistress"],
    "tavern_tale": ["lecter", "courtesan", "citizen"],
    "court_gossip": ["lecter", "wife", "mistress", "advisor"],
}

# Rich contextual bridge sentences to keep Corpus A documents varied (>100 words each)
EXTRA_ATMOSPHERE: list[str] = [
    "Torchlight flickered across the wet flagstones while sentries stamped frost from their boots.",
    "Along the river wharves, barges groaned against hemp ropes as dockhands loaded barrels of salted herring.",
    "Inside the High Citadel, hearth fires crackled with seasoned oak while couriers shook snow from their wool cloaks.",
    "The bronze bells of Silvergate tolled the watch, their low note carrying past the granary roofs.",
    "Down in the Lower Quarter, bakers stoked their brick ovens before dawn, filling the lanes with the scent of rye.",
    "Iron braziers hissed in the sleet, casting long shadows behind the banner-poles of the northern vanguard.",
    "Scribes warmed stiff fingers over charcoal pans as wax seals cooled across fresh strips of parchment.",
    "From the Amber Terraces, one could see the pale mist rising off the Red River and the dark timber line beyond.",
    "In the courtyard armory, sparks jumped off grindstones as apprentices honed pike tips for the spring muster.",
    "Minstrels in the harbor parlors tuned cedar lutes while veterans traded quiet wagers over spiced ale.",
]

EXTRA_REFLECTIONS: list[str] = [
    "Those who stood nearest King Lecter noticed how swiftly his expression shifted from cold calculation to dry amusement.",
    "General Thorne remarked afterward that discipline in winter wins more campaigns than fury in summer.",
    "Chancellor Vane kept his ledger closed beneath his arm, already tallying what the next quarter's tolls might yield.",
    "Queen Helena watched the hall with measured poise, missing neither a hushed whisper nor a reluctant bow.",
    "Lady Lyra listened from the shadowed alcove, recognizing the quiet fatigue beneath the king's steady voice.",
    "Even the sharpest gossips of the Winter Court admitted that Asguard's crown rested on broad, stubborn shoulders.",
    "Word of the evening traveled from Silvergate to Salt Quay before sunrise, gaining a fresh flourish at every hearth.",
    "By the time the moon cleared Blackpine Ridge, both nobles and commoners knew the king had already thought two moves ahead.",
]


def _generate_corpus_a_doc(idx: int, doc_type: str, rng: random.Random) -> dict[str, Any]:
    era = rng.choice(ERAS)
    region = rng.choice(REGIONS)
    weather = rng.choice(SEASONS_AND_WEATHER)
    house = rng.choice(NOBLE_HOUSES)
    motif = rng.choice(OBJECTS_AND_MOTIFS)
    citizen_name = rng.choice(SOLDIER_AND_CITIZEN_NAMES)
    courtesan_name = rng.choice(COURTESAN_NAMES)
    army_detail = rng.choice(ARMY_DETAILS)

    fmt = {
        "region": region,
        "weather": weather,
        "house": house,
        "motif": motif,
        "citizen_name": citizen_name,
        "courtesan_name": courtesan_name,
        "army_detail": army_detail,
        "era_label": ERA_LABELS[era],
    }

    opening = rng.choice(CORPUS_A_OPENINGS[doc_type]).format(**fmt)
    atmo1, atmo2 = rng.sample(EXTRA_ATMOSPHERE, k=2)

    middles_pool = CORPUS_A_MIDDLES[doc_type]
    k_mid = rng.randint(3, min(4, len(middles_pool)))
    chosen_middles = [m.format(**fmt) for m in rng.sample(middles_pool, k=k_mid)]

    reflection = rng.choice(EXTRA_REFLECTIONS)
    ending = rng.choice(CORPUS_A_ENDINGS[doc_type]).format(**fmt)

    # Second paragraph variation with another region/weather detail
    region2 = rng.choice([r for r in REGIONS if r != region])
    house2 = rng.choice([h for h in NOBLE_HOUSES if h != house])
    bridge = (
        f"Reports from {region2} echoed the same urgency, for riders loyal to {house2} "
        f"watched closely to see whether {motif} would carry its old authority through the season."
    )

    sentences = [opening, atmo1, chosen_middles[0], chosen_middles[1], bridge, atmo2]
    sentences.extend(chosen_middles[2:])
    sentences.extend([reflection, ending])
    text = " ".join(sentences)

    return {
        "id": f"lore_{idx:06d}",
        "doc_type": doc_type,
        "era": era,
        "characters": list(DOC_TYPE_CHARACTERS[doc_type]),
        "text": text,
    }


def _generate_corpus_b_conv(
    idx: int,
    persona_id: str,
    rng: random.Random,
    topic_idx: int | None = None,
) -> dict[str, Any]:
    meta = PERSONA_META[persona_id]
    interlocutor_name = rng.choice(meta["interlocutor_names"])
    scene = rng.choice(meta["scenes"])
    mood = rng.choice(MOODS)
    topics = PERSONA_TOPICS[persona_id]
    topic_obj = topics[topic_idx % len(topics)] if topic_idx is not None else rng.choice(topics)

    bank = PERSONA_TURN_BANKS[persona_id]
    region = rng.choice(REGIONS)
    weather = rng.choice(SEASONS_AND_WEATHER)
    motif = rng.choice(OBJECTS_AND_MOTIFS)
    house = rng.choice(NOBLE_HOUSES)

    fmt = {
        "issue": topic_obj["issue"],
        "detail": topic_obj["detail"],
    }

    # Build 2 or 3 exchanges (4 or 6 turns), occasionally 4 exchanges (8 turns)
    n_exchanges = rng.choices([2, 3, 4], weights=[0.20, 0.55, 0.25], k=1)[0]

    u1_core = rng.choice(bank["u1"]).format(**fmt)
    if rng.random() < 0.65:
        u1 = f"{rng.choice(MOOD_OPENERS[mood])} {u1_core}"
    else:
        u1 = f"Outside, {weather} rattles the stone. {u1_core}"

    l1_core = rng.choice(bank["l1"]).format(**fmt)
    if rng.random() < 0.60:
        l1 = f"{l1_core} {rng.choice(MOOD_LECTER_ASIDES[mood])}"
    else:
        l1 = f"{l1_core} Even near {region}, {motif} reminds me what is at stake."

    u2_core = rng.choice(bank["u2"])
    if rng.random() < 0.50:
        u2 = f"{u2_core} People near {region} are already talking about {house}."
    else:
        u2 = u2_core

    l2_core = rng.choice(bank["l2"])
    if rng.random() < 0.50:
        l2 = f"{l2_core} Let {house} test my patience if they dare."
    else:
        l2 = l2_core

    turns: list[dict[str, str]] = [
        {"speaker": "user", "text": u1},
        {"speaker": "lecter", "text": l1},
        {"speaker": "user", "text": u2},
        {"speaker": "lecter", "text": l2},
    ]

    if n_exchanges >= 3:
        u3 = rng.choice(bank["u3"])
        l3 = rng.choice(bank["l3"])
        if rng.random() < 0.45:
            l3 = f"{l3} {rng.choice(MOOD_LECTER_ASIDES[mood])}"
        turns.append({"speaker": "user", "text": u3})
        turns.append({"speaker": "lecter", "text": l3})

    if n_exchanges >= 4:
        # Add a rich closing beat grounded in scene/weather
        u4_pool = [
            f"Before you go, listen to {weather} against the walls—do you ever wish you could leave {region} behind?",
            f"One last thing: if riders arrive from {region} before dawn, how shall we answer {house}?",
            f"Keep {motif} close tonight; winter in Asguard rarely forgives a careless step.",
        ]
        l4_pool = [
            f"Asguard is in my blood, frost and all. Whatever rides out of {region}, we meet it standing.",
            f"If {house} knocks before dawn, they will find me awake and ready. Now let the night have its quiet.",
            f"I have survived Valen and three winters in the Frostmarch; I do not plan on growing careless tonight.",
        ]
        turns.append({"speaker": "user", "text": rng.choice(u4_pool)})
        turns.append({"speaker": "lecter", "text": rng.choice(l4_pool)})

    # Vary topic slug slightly with scene/era sub-bucket? No—keep canonical topic slug
    # so stratified topic-grouped splitting prevents topic leakage!
    return {
        "id": f"conv_{idx:06d}",
        "persona_id": persona_id,
        "interlocutor_name": interlocutor_name,
        "scene": scene,
        "mood": mood,
        "topic": f"{persona_id}:{topic_obj['slug']}",
        "turns": turns,
    }


def generate_corpus_a(num_docs: int = 3200, seed: int = 42) -> list[dict[str, Any]]:
    """Generate Corpus A documents (gold set + combinatorial expansion)."""
    rng = random.Random(seed)
    docs: list[dict[str, Any]] = [dict(d) for d in GOLD_CORPUS_A]
    for i in range(1, num_docs + 1):
        doc_type = DOC_TYPES[(i - 1) % len(DOC_TYPES)]
        docs.append(_generate_corpus_a_doc(i, doc_type, rng))
    rng.shuffle(docs)
    return docs


def generate_corpus_b(num_convs: int = 5000, seed: int = 42) -> list[dict[str, Any]]:
    """Generate Corpus B conversations strictly balanced across all 6 personas."""
    rng = random.Random(seed + 101)
    convs: list[dict[str, Any]] = [dict(c) for c in GOLD_CORPUS_B]

    # Allocate counts according to exact target shares in specs/01_DATASET_SPEC.md
    allocated = 0
    persona_counts: dict[str, int] = {}
    for p in PERSONA_IDS[:-1]:
        cnt = int(round(num_convs * PERSONA_META[p]["share"]))
        persona_counts[p] = cnt
        allocated += cnt
    persona_counts[PERSONA_IDS[-1]] = max(0, num_convs - allocated)

    conv_idx = 1
    for p in PERSONA_IDS:
        cnt = persona_counts[p]
        for j in range(cnt):
            convs.append(_generate_corpus_b_conv(conv_idx, p, rng, topic_idx=j))
            conv_idx += 1

    rng.shuffle(convs)
    return convs


def generate_eval_probes() -> list[dict[str, Any]]:
    """Generate 30 fixed evaluation probes (5 per persona, including multi-turn probes)."""
    probes: list[dict[str, Any]] = []
    probe_idx = 1
    for persona_id in PERSONA_IDS:
        meta = PERSONA_META[persona_id]
        topics = PERSONA_TOPICS[persona_id]
        bank = PERSONA_TURN_BANKS[persona_id]
        scenes = meta["scenes"]
        for k in range(5):
            topic_obj = topics[k]
            mood = MOODS[(k * 2) % len(MOODS)]
            scene = scenes[k % len(scenes)]
            fmt = {"issue": topic_obj["issue"], "detail": topic_obj["detail"]}
            history: list[dict[str, str]] = []
            if k >= 3:
                # Multi-turn history probe
                history.append({"speaker": "user", "text": bank["u1"][k % len(bank["u1"])].format(**fmt)})
                history.append({"speaker": "lecter", "text": bank["l1"][k % len(bank["l1"])].format(**fmt)})
                prompt_text = bank["u2"][k % len(bank["u2"])]
            else:
                prompt_text = bank["u1"][k % len(bank["u1"])].format(**fmt)

            probes.append(
                {
                    "id": f"probe_{probe_idx:02d}_{persona_id}",
                    "persona_id": persona_id,
                    "interlocutor_name": meta["interlocutor_names"][0],
                    "scene": scene,
                    "mood": mood,
                    "topic": f"{persona_id}:{topic_obj['slug']}",
                    "history": history,
                    "user_prompt": prompt_text,
                }
            )
            probe_idx += 1
    return probes


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw Corpus A, Corpus B, and eval probes.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--eval-probes-path", type=Path, default=Path("data/eval_probes.jsonl"))
    parser.add_argument("--num-corpus-a", type=int, default=3500)
    parser.add_argument("--num-corpus-b", type=int, default=5500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    corpus_a = generate_corpus_a(num_docs=args.num_corpus_a, seed=args.seed)
    corpus_b = generate_corpus_b(num_convs=args.num_corpus_b, seed=args.seed)
    probes = generate_eval_probes()

    write_jsonl(corpus_a, args.raw_dir / "corpus_a_raw.jsonl")
    write_jsonl(corpus_b, args.raw_dir / "corpus_b_raw.jsonl")
    write_jsonl(probes, args.eval_probes_path)

    print(
        f"Generated {len(corpus_a)} Corpus A docs, {len(corpus_b)} Corpus B convs, "
        f"and {len(probes)} eval probes."
    )


if __name__ == "__main__":
    main()
