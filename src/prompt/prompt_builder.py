"""Module that defines the PromptBuilder class for constructing prompts from blocks.

ブロックからプロンプトを構築するPromptBuilderクラスを定義するモジュール。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


class PromptBuilder:
    """Class for building prompts from block templates.

    ブロックテンプレートからプロンプトを構築するクラス。
    """

    def __init__(
        self,
        blocks_dir: Path,
        orders: dict[str, list[str]],
        formatting: dict[str, dict[str, Any]],
        intensities: dict[str, str],
    ) -> None:
        """Initialize the PromptBuilder.

        PromptBuilderを初期化する。

        Args:
            blocks_dir: Directory containing block templates
            orders: Order configurations (O1, O2, O3)
            formatting: Formatting configurations (F0, F1, F2, F3, F4)
            intensities: Intensity configurations (Eweak, Emid)
        """
        self.blocks_dir = blocks_dir
        self.orders = orders
        self.formatting = formatting
        self.intensities = intensities
        self._block_cache: dict[str, str] = {}

    def _load_block(self, block_id: str, intensity: str | None = None) -> str:
        """Load a block template from file.

        ブロックテンプレートをファイルから読み込む。

        Args:
            block_id: Block identifier (A, B, C, D, E, F, G)
            intensity: Intensity level for G block (Eweak, Eformat, etc.)

        Returns:
            Block template content
        """
        if block_id == "G" and intensity:
            file_name = f"{self.intensities[intensity]}.jinja"
        else:
            block_names = {
                "A": "instruction.jinja",
                "B": "identity.jinja",
                "C": "rules.jinja",
                "D": "game_state.jinja",
                "E": "event.jinja",
                "F": "history.jinja",
                "G": "constraints.jinja",
                "H": "daily_summary.jinja",
                "I": "evaluation.jinja",
                "J": "immediate_context.jinja",
                "K": "exit_condition.jinja",
            }
            file_name = block_names.get(block_id, f"{block_id}.jinja")

        cache_key = f"{block_id}_{intensity}" if block_id == "G" else block_id
        if cache_key in self._block_cache:
            return self._block_cache[cache_key]

        file_path = self.blocks_dir / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Block template not found: {file_path}")

        content = file_path.read_text(encoding="utf-8")
        self._block_cache[cache_key] = content
        return content

    def _convert_bullets_to_prose(self, text: str) -> str:
        """Convert bullet points to prose paragraphs.

        箇条書きを短文段落に変換する。

        Args:
            text: Text with bullet points

        Returns:
            Text converted to prose format
        """
        lines = text.split("\n")
        result_lines = []
        bullet_buffer = []

        def flush_bullets() -> None:
            """Flush accumulated bullet points as a sentence."""
            if bullet_buffer:
                # Remove bullet markers and join with commas
                items = [item.lstrip("- ").strip() for item in bullet_buffer]
                if len(items) == 1:
                    result_lines.append(items[0] + "。")
                else:
                    # Join items: "A、B、C。"
                    result_lines.append("、".join(items) + "。")
                bullet_buffer.clear()

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("- "):
                bullet_buffer.append(stripped)
            else:
                flush_bullets()
                if stripped:
                    result_lines.append(stripped)

        flush_bullets()
        return "\n".join(result_lines)

    def _format_heading(
        self,
        heading: str,
        fmt_config: dict[str, Any],
        perturbation: dict[str, Any] | None = None,
    ) -> str:
        """Format a heading with prefix and suffix.

        見出しにプレフィックスとサフィックスを付与する。

        Args:
            heading: The heading text
            fmt_config: Formatting configuration
            perturbation: Optional perturbation configuration

        Returns:
            Formatted heading string
        """
        # Check for perturbation: introduce_typo
        if perturbation and perturbation.get("type") == "introduce_typo":
            if perturbation.get("location") == "heading":
                if perturbation.get("target") == heading:
                    heading = perturbation.get("typo", heading)

        prefix = fmt_config.get("heading_prefix", "")
        suffix = fmt_config.get("heading_suffix", "")
        return f"{prefix}{heading}{suffix}"

    def build(
        self,
        order_id: str,
        formatting_id: str,
        intensity_id: str,
        drop_blocks: list[str] | None = None,
        perturbation: dict[str, Any] | None = None,
    ) -> str:
        """Build a prompt template from the specified configuration.

        指定された設定からプロンプトテンプレートを構築する。

        Args:
            order_id: Order configuration ID (O1, O2, O3)
            formatting_id: Formatting configuration ID (F0, F1, F2, F3, F4)
            intensity_id: Intensity configuration ID (Eweak, Emid)
            drop_blocks: List of block IDs to drop (for ablation)
            perturbation: Perturbation configuration (for robustness testing)

        Returns:
            Constructed prompt template string
        """
        block_ids = self.orders[order_id].copy()
        fmt_config = self.formatting[formatting_id]

        # Apply drop_blocks for ablation
        if drop_blocks:
            block_ids = [bid for bid in block_ids if bid not in drop_blocks]

        parts = []
        separator_line = fmt_config.get("block_separator_line", "")
        convert_to_prose = fmt_config.get("convert_to_prose", False)
        use_xml_closing_tags = fmt_config.get("use_xml_closing_tags", False)

        for block_id in block_ids:
            block_content = self._load_block(block_id, intensity_id)

            # Apply prose conversion if configured
            if convert_to_prose:
                block_content = self._convert_bullets_to_prose(block_content)

            # Apply heading if configured
            if fmt_config.get("show_headings", False):
                heading = fmt_config["heading_map"].get(block_id, "")
                if heading:
                    # Check for perturbation: remove_heading
                    if perturbation and perturbation.get("type") == "remove_heading":
                        if perturbation.get("target") == block_id:
                            # Skip heading for this block
                            parts.append(block_content.strip())
                            continue

                    formatted_heading = self._format_heading(heading, fmt_config, perturbation)
                    # XML closing tag support
                    if use_xml_closing_tags:
                        parts.append(f"{formatted_heading}\n{block_content.strip()}\n</{heading}>")
                    else:
                        parts.append(f"{formatted_heading}\n{block_content.strip()}")
                else:
                    parts.append(block_content.strip())
            else:
                parts.append(block_content.strip())

        # Join blocks with separator
        block_sep = fmt_config.get("block_sep", "\n")

        if separator_line:
            # Insert separator line between blocks
            joined_parts = []
            for i, part in enumerate(parts):
                joined_parts.append(part)
                if i < len(parts) - 1:
                    joined_parts.append(separator_line)
            prompt_template = block_sep.join(joined_parts)
        else:
            prompt_template = block_sep.join(parts)

        # Apply perturbation: reduce_newlines
        if perturbation and perturbation.get("type") == "reduce_newlines":
            level = perturbation.get("level", 1)
            for _ in range(level):
                prompt_template = prompt_template.replace("\n\n", "\n")

        # Apply perturbation: append_ambiguous_line
        if perturbation and perturbation.get("type") == "append_ambiguous_line":
            text = perturbation.get("text", "")
            prompt_template = prompt_template + "\n" + text

        return prompt_template

    def get_block_content(self, block_id: str, intensity_id: str | None = None) -> str:
        """Get the raw content of a block template.

        ブロックテンプレートの生の内容を取得する。

        Args:
            block_id: Block identifier (A, B, C, D, E)
            intensity_id: Intensity level for E block

        Returns:
            Block template content
        """
        return self._load_block(block_id, intensity_id)
