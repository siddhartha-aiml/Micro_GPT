"""Interactive Rich terminal CLI harness for King Lecter of Asguard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.harness.context import (
    DEFAULT_SCENES,
    PERSONA_DISPLAY_NAMES,
    VALID_MOODS,
    VALID_PERSONAS,
    SessionState,
)
from src.harness.engine import GenerationStats, InferenceEngine
from src.harness.sampler import SamplingConfig
from src.harness.storage import SessionStore

BANNER_TITLE = "KING LECTER OF ASGUARD — MICRO-GPT CHAT HARNESS"


class LecterCLI:
    """Interactive and single-shot CLI controller around `InferenceEngine`."""

    def __init__(
        self,
        engine: InferenceEngine,
        store: SessionStore,
        state: SessionState,
        console: Console | None = None,
    ) -> None:
        self.engine = engine
        self.store = store
        self.state = state
        self.console = console or Console()
        self.last_stats: GenerationStats | None = None
        self.should_exit = False

    def print_banner(self) -> None:
        info = self.engine.info()
        persona_name = PERSONA_DISPLAY_NAMES.get(
            self.state.persona_id, self.state.persona_id
        )
        body = (
            f"[bold gold1]Persona:[/] {self.state.persona_id} ({persona_name})   "
            f"[bold gold1]Scene:[/] {self.state.scene}   "
            f"[bold gold1]Mood:[/] {self.state.mood}\n"
            f"[dim]Session: {self.state.session_id} | Device: {info['device']} | "
            f"Params: {info['num_parameters']:,} | Stage: {info['stage']} (step {info['step']})[/]\n"
            f"[dim]Commands: /persona /scene /mood /params /status /undo /regen /save /load /reset /help /quit[/]"
        )
        self.console.print(
            Panel(body, title=f"[bold red]{BANNER_TITLE}[/]", border_style="gold3")
        )

    def _print_help(self) -> None:
        table = Table(title="Slash Commands", border_style="dim")
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description")
        commands = [
            ("/persona <id>", f"Switch interlocutor ({', '.join(VALID_PERSONAS)})"),
            ("/scene <name>", "Change active setting (e.g. royal_chambers, war_tent)"),
            ("/mood <name>", f"Change tone ({', '.join(VALID_MOODS)})"),
            ("/params [k=v ...]", "Inspect or update temp, top_k, min_p, top_p, rep, freq, pres, max_tokens, seed"),
            ("/status", "Show session state, token counts, and last generation speed"),
            ("/undo", "Remove the last (user, lecter) exchange"),
            ("/regen", "Regenerate Lecter's reply to the most recent user message"),
            ("/save [name]", "Save session to SQLite (and export JSON if name given)"),
            ("/load <id>", "Load a saved session by ID"),
            ("/reset", "Clear conversation history while keeping persona/scene/mood"),
            ("/quit", "Save state and exit"),
        ]
        for cmd, desc in commands:
            table.add_row(cmd, desc)
        self.console.print(table)

    def _parse_params_update(self, args: list[str]) -> str:
        if not args:
            s = self.state.sampling
            return (
                f"temp={s.temperature} top_k={s.top_k} min_p={s.min_p} top_p={s.top_p} "
                f"rep={s.repetition_penalty} freq={s.frequency_penalty} "
                f"pres={s.presence_penalty} max_tokens={s.max_new_tokens} seed={s.seed}"
            )
        key_map = {
            "temp": ("temperature", float),
            "temperature": ("temperature", float),
            "top_k": ("top_k", int),
            "min_p": ("min_p", float),
            "top_p": ("top_p", float),
            "rep": ("repetition_penalty", float),
            "repetition_penalty": ("repetition_penalty", float),
            "freq": ("frequency_penalty", float),
            "frequency_penalty": ("frequency_penalty", float),
            "pres": ("presence_penalty", float),
            "presence_penalty": ("presence_penalty", float),
            "max_tokens": ("max_new_tokens", int),
            "max_new_tokens": ("max_new_tokens", int),
            "seed": ("seed", lambda v: None if v.lower() in ("none", "null") else int(v)),
        }
        updated: list[str] = []
        for token in args:
            if "=" not in token:
                return f"Invalid parameter '{token}'. Expected key=value (e.g. temp=0.75)."
            key, raw_val = token.split("=", 1)
            spec = key_map.get(key.lower())
            if spec is None:
                return f"Unknown parameter '{key}'."
            attr, caster = spec
            try:
                val = caster(raw_val)
            except ValueError:
                return f"Invalid value '{raw_val}' for '{key}'."
            setattr(self.state.sampling, attr, val)
            updated.append(f"{attr}={val}")
        self.store.save_session(self.state)
        return "Updated sampling: " + ", ".join(updated)

    def handle_slash_command(self, line: str) -> str:
        """Execute a slash command and return a human-readable status message."""
        parts = line.strip().split()
        if not parts:
            return ""
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == "/help":
            self._print_help()
            return "Displayed help."

        if cmd == "/persona":
            if not args:
                return f"Active persona: {self.state.persona_id}. Valid: {', '.join(VALID_PERSONAS)}"
            target = args[0].lower()
            if target not in VALID_PERSONAS:
                return f"Unknown persona '{target}'. Valid: {', '.join(VALID_PERSONAS)}"
            prev_default = DEFAULT_SCENES.get(self.state.persona_id)
            self.state.persona_id = target
            if self.state.scene == prev_default and target in DEFAULT_SCENES:
                self.state.scene = DEFAULT_SCENES[target]
            self.engine.invalidate_session_cache(self.state.session_id)
            self.store.save_session(self.state)
            return f"Switched persona to '{target}' (scene: {self.state.scene})."

        if cmd == "/scene":
            if not args:
                return f"Active scene: {self.state.scene}"
            self.state.scene = "_".join(args).lower()
            self.engine.invalidate_session_cache(self.state.session_id)
            self.store.save_session(self.state)
            return f"Switched scene to '{self.state.scene}'."

        if cmd == "/mood":
            if not args:
                return f"Active mood: {self.state.mood}. Valid: {', '.join(VALID_MOODS)}"
            target = args[0].lower()
            if target not in VALID_MOODS:
                return f"Unknown mood '{target}'. Valid: {', '.join(VALID_MOODS)}"
            self.state.mood = target
            self.engine.invalidate_session_cache(self.state.session_id)
            self.store.save_session(self.state)
            return f"Switched mood to '{target}'."

        if cmd == "/params":
            return self._parse_params_update(args)

        if cmd == "/status":
            stats_line = (
                f"last_prompt={self.last_stats.prompt_tokens}tok "
                f"last_gen={self.last_stats.generated_tokens}tok "
                f"speed={self.last_stats.tokens_per_sec} tok/s "
                f"ttft={self.last_stats.ttft_ms}ms "
                f"stop={self.last_stats.stop_reason}"
                if self.last_stats
                else "no turns generated yet"
            )
            return (
                f"session={self.state.session_id} persona={self.state.persona_id} "
                f"scene={self.state.scene} mood={self.state.mood} "
                f"turns={len(self.state.turns)} | {stats_line}"
            )

        if cmd == "/undo":
            removed = self.state.undo_last_exchange()
            if not removed:
                return "Nothing to undo."
            self.engine.invalidate_session_cache(self.state.session_id)
            self.store.save_session(self.state)
            return f"Undid {len(removed)} turn(s). Remaining turns: {len(self.state.turns)}."

        if cmd == "/regen":
            if not self.state.turns:
                return "No previous turn to regenerate."
            if self.state.turns[-1].speaker == "lecter":
                self.state.turns.pop()
            if not self.state.turns or self.state.turns[-1].speaker != "user":
                return "No user message found to regenerate."
            last_user = self.state.turns.pop().text
            self.engine.invalidate_session_cache(self.state.session_id)
            reply = self.run_turn(last_user)
            return f"Regenerated ({len(reply)} chars)."

        if cmd == "/save":
            self.store.save_session(self.state)
            if args:
                export_name = args[0]
                out_path = Path("data/sessions") / (
                    export_name if export_name.endswith(".json") else f"{export_name}.json"
                )
                self.store.export_json(self.state.session_id, out_path)
                return f"Saved session '{self.state.session_id}' and exported to {out_path}."
            return f"Saved session '{self.state.session_id}' to {self.store.db_path}."

        if cmd == "/load":
            if not args:
                sessions = self.store.list_sessions(limit=10)
                if not sessions:
                    return "No saved sessions found."
                listing = ", ".join(
                    f"{s['session_id']}({s['persona_id']},{s['turn_count']}t)"
                    for s in sessions
                )
                return f"Usage: /load <session_id>. Recent: {listing}"
            loaded = self.store.load_session(args[0])
            if loaded is None:
                return f"Session '{args[0]}' not found."
            self.engine.invalidate_session_cache(self.state.session_id)
            self.state = loaded
            self.engine.invalidate_session_cache(self.state.session_id)
            return (
                f"Loaded session '{loaded.session_id}' "
                f"(persona={loaded.persona_id}, scene={loaded.scene}, mood={loaded.mood}, "
                f"turns={len(loaded.turns)})."
            )

        if cmd == "/reset":
            self.state.turns.clear()
            self.engine.invalidate_session_cache(self.state.session_id)
            self.store.save_session(self.state)
            return "Cleared conversation history."

        if cmd in ("/quit", "/exit"):
            self.store.save_session(self.state)
            self.should_exit = True
            return f"Saved session '{self.state.session_id}'. Farewell."

        return f"Unknown command '{cmd}'. Type /help for available commands."

    def run_turn(self, user_text: str, stream_output: bool = True) -> str:
        """Stream a single turn to the console and persist to storage."""
        if stream_output:
            self.console.print("[bold red]Lecter:[/] ", end="")

        reply_text = ""
        for event in self.engine.stream_reply(self.state, user_text):
            if not event.done and stream_output:
                self.console.print(Text(event.delta), end="", soft_wrap=True)
            elif event.done:
                reply_text = event.text
                self.last_stats = event.stats

        if stream_output:
            self.console.print()
        self.store.save_session(self.state)
        return reply_text

    def run_interactive(self) -> None:
        """Start the interactive REPL loop."""
        self.print_banner()
        while not self.should_exit:
            persona_label = PERSONA_DISPLAY_NAMES.get(
                self.state.persona_id, self.state.persona_id
            )
            try:
                user_input = self.console.input(
                    f"[bold cyan]{persona_label} ({self.state.persona_id})>[/] "
                )
            except (EOFError, KeyboardInterrupt):
                self.store.save_session(self.state)
                self.console.print("\n[dim]Session saved. Farewell.[/]")
                break

            stripped = user_input.strip()
            if not stripped:
                continue

            if stripped.startswith("/"):
                msg = self.handle_slash_command(stripped)
                if msg:
                    self.console.print(f"[dim]{msg}[/]")
                continue

            self.run_turn(stripped, stream_output=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lecter-cli",
        description="Interactive & single-shot chat harness for King Lecter Micro-GPT",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/lecter_sft_best.pt",
        help="Path to trained LecterMicroGPT checkpoint (.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        default="checkpoints/tokenizer/tokenizer.json",
        help="Path to BPE tokenizer.json",
    )
    parser.add_argument(
        "--db",
        default="data/sessions.db",
        help="Path to SQLite session store",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto | mps | cuda | cpu",
    )
    parser.add_argument(
        "--persona",
        default="wife",
        choices=list(VALID_PERSONAS),
        help="Initial interlocutor persona",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Initial scene (defaults to canonical scene for persona)",
    )
    parser.add_argument(
        "--mood",
        default="tense",
        choices=list(VALID_MOODS),
        help="Initial emotional mood",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Resume an existing session ID from storage",
    )
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--rep-penalty", type=float, default=1.12)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--once",
        default=None,
        help="Send a single non-interactive prompt, print Lecter's reply, and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    sampling = SamplingConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        min_p=args.min_p,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    engine = InferenceEngine.from_checkpoint(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device,
    )
    store = SessionStore(db_path=args.db)

    if args.session:
        state = store.load_session(args.session)
        if state is None:
            print(f"Session '{args.session}' not found.", file=sys.stderr)
            return 1
        state.sampling = sampling
    else:
        state = store.create_session(
            persona_id=args.persona,
            scene=args.scene or DEFAULT_SCENES.get(args.persona, "royal_chambers"),
            mood=args.mood,
            sampling=sampling,
        )

    if args.once is not None:
        reply, _ = engine.generate_reply(state, args.once)
        store.save_session(state)
        print(reply)
        return 0

    cli = LecterCLI(engine=engine, store=store, state=state)
    cli.run_interactive()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
