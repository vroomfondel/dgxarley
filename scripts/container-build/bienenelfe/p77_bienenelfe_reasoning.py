"""[dgxarley] Reasoning parser `bienenelfe` for Bienenelfe 1.1: thinking switch decided like the chat template.

The Bienenelfe template turns thinking off when `reasoning_effort` is "none" and only without any effort falls back to
`enable_thinking is false`. SGLang's generic `enable_thinking` branch of `_get_reasoning_from_request` reads the toggle
alone, so `reasoning_effort: "none"` leaves force_reasoning on and the whole answer lands in `reasoning_content`.
Port of `thinking_enabled` in aleph_alpha_inference/reasoning.py (Apache-2.0, see LICENSE.aleph-alpha).

Edits: parser/reasoning_parser_names.py (argparse choice), parser/reasoning_parser.py (BienenelfeDetector on Qwen3Detector, map entry `bienenelfe`; reasoning_default stays
"enable_thinking" so toggle resolution and Anthropic thinking keep working), entrypoints/openai/serving_chat.py
(`_get_reasoning_from_request`) and serving_responses.py (`_is_thinking_enabled_for_request`). The chat path sees the
effort in `request.reasoning_effort` (serving_chat pops it out of chat_template_kwargs first).

Baked in at build time; every edit only acts for `--reasoning-parser bienenelfe`. Idempotent. Delete when upstream ships it.
"""

from _patchlib import Patch

DETECTOR_ANCHOR = "class ReasoningParser:\n"
DETECTOR_NEW = """class BienenelfeDetector(Qwen3Detector):
    @staticmethod
    def thinking_enabled(chat_template_kwargs, reasoning_effort=None) -> bool:
        kwargs = chat_template_kwargs or {}
        effort = reasoning_effort if reasoning_effort is not None else kwargs.get("reasoning_effort")
        if effort is not None:
            return effort != "none"
        return kwargs.get("enable_thinking") is not False


"""
MAP_OLD = '        "qwen3": Qwen3Detector,\n'
MAP_NEW = MAP_OLD + '        "bienenelfe": BienenelfeDetector,\n'

CHAT_OLD = """        if self.reasoning_parser == "minimax-m3":
            # M3 template prefills"""
CHAT_NEW = (
    """        if self.reasoning_parser == "bienenelfe":
            from sglang.srt.parser.reasoning_parser import BienenelfeDetector

            return BienenelfeDetector.thinking_enabled(
                request.chat_template_kwargs, request.reasoning_effort
            )

"""
    + CHAT_OLD
)

RESPONSES_OLD = """        if not self.reasoning_parser:
            return False
        # an explicit toggle wins; the key differs by family (enable_thinking vs thinking)."""
RESPONSES_NEW = """        if not self.reasoning_parser:
            return False
        if self.reasoning_parser == "bienenelfe":
            from sglang.srt.parser.reasoning_parser import BienenelfeDetector

            return BienenelfeDetector.thinking_enabled(
                request.chat_template_kwargs,
                request.reasoning.effort if request.reasoning is not None else None,
            )
        # an explicit toggle wins; the key differs by family (enable_thinking vs thinking)."""

parser_patch = Patch(name="BienenelfeDetector", target="sglang/srt/parser/reasoning_parser.py")


@parser_patch.run
def _parser(p: Patch) -> None:
    p.replace(DETECTOR_ANCHOR, DETECTOR_NEW + DETECTOR_ANCHOR, marker="class BienenelfeDetector(")
    p.replace(MAP_OLD, MAP_NEW, marker='"bienenelfe": BienenelfeDetector')


chat_patch = Patch(name="bienenelfe thinking switch (chat)", target="sglang/srt/entrypoints/openai/serving_chat.py")


@chat_patch.run
def _chat(p: Patch) -> None:
    p.replace(CHAT_OLD, CHAT_NEW, marker='self.reasoning_parser == "bienenelfe"')


responses_patch = Patch(
    name="bienenelfe thinking switch (responses)",
    target="sglang/srt/entrypoints/openai/serving_responses.py",
)


@responses_patch.run
def _responses(p: Patch) -> None:
    p.replace(RESPONSES_OLD, RESPONSES_NEW, marker='self.reasoning_parser == "bienenelfe"')


NAMES_OLD = '    "xing4_0",\n'
NAMES_NEW = NAMES_OLD + '    "bienenelfe",\n'

names_patch = Patch(name="bienenelfe parser name", target="sglang/srt/parser/reasoning_parser_names.py")


@names_patch.run
def _names(p: Patch) -> None:
    p.replace(NAMES_OLD, NAMES_NEW, marker='    "bienenelfe",')
