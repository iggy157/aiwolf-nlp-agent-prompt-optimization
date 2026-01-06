"""History management module for AgentBench-style message handling.

AgentBench式のメッセージ履歴管理モジュール.
u0（初期化プロンプト）を固定し、talkメッセージのみを予算内でトリムする.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass
class TaggedMessage:
    """A message with metadata tags for history management.

    履歴管理用のメタデータタグ付きメッセージ.
    """

    message: BaseMessage
    tag: Literal["pin", "req"]
    request_type: str | None = None
    index: int = 0


@dataclass
class MessagePair:
    """A Human+AI message pair for pair-based trimming.

    ペア単位トリミング用のHuman+AIメッセージペア.
    """

    human: TaggedMessage
    ai: TaggedMessage | None = None
    tokens: int = 0


class HistoryManager:
    """Manages LLM message history with AgentBench-style trimming.

    AgentBench式のトリミングを行うLLMメッセージ履歴マネージャー.

    Features:
    - u0 (initialize prompt) is pinned and never deleted
    - Only talk messages are trimmed when budget exceeded
    - NOTICE is prepended to u0 when trimming occurs (with deduplication)
    - Trimming is done in Human+AI pairs to maintain context coherence
    - Full history is preserved for logging
    """

    # Pattern to match existing NOTICE lines for deduplication
    # Simple pattern: any line starting with [NOTICE] (language-agnostic)
    NOTICE_PATTERN = re.compile(r"^\[NOTICE\].*$\n*", re.MULTILINE)

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize the HistoryManager.

        Args:
            config: Configuration dictionary containing history_manager settings
        """
        hm_config = config.get("history_manager", {})
        self.enabled = hm_config.get("enabled", False)
        self.budget_tokens = hm_config.get("budget_tokens", 3500)
        self.trim_targets = set(hm_config.get("trim_targets", ["talk"]))
        self.notice_language = hm_config.get("notice_language", "en")
        self.notice_template_jp = hm_config.get(
            "notice_template_jp",
            "[NOTICE] talk履歴: {n}ペアが省略されています。",
        )
        self.notice_template_en = hm_config.get(
            "notice_template_en",
            "[NOTICE] talk history: {n} pairs are omitted.",
        )

        # Internal state
        self._tagged_history: list[TaggedMessage] = []
        self._u0_message: TaggedMessage | None = None
        self._message_index: int = 0

        # Stats for last build
        self._last_omitted_count: int = 0
        self._last_inference_tokens: int = 0

    def reset(self) -> None:
        """Reset all history state for a new game.

        新しいゲームのために履歴状態をリセットする.
        """
        self._tagged_history = []
        self._u0_message = None
        self._message_index = 0
        self._last_omitted_count = 0
        self._last_inference_tokens = 0

    def has_u0(self) -> bool:
        """Check if u0 (pinned initialize message) has been set.

        u0（固定初期化メッセージ）が設定されているかを確認する.

        Returns:
            True if u0 is set, False otherwise
        """
        return self._u0_message is not None

    def add_message(
        self,
        message: BaseMessage,
        request_type: str | None = None,
        is_pinned: bool = False,
    ) -> None:
        """Add a message to the history with appropriate tagging.

        適切なタグ付けでメッセージを履歴に追加する.

        Args:
            message: The LangChain message to add
            request_type: The request type (e.g., "initialize", "talk")
            is_pinned: Whether this message should be pinned (u0)
        """
        tag: Literal["pin", "req"] = "pin" if is_pinned else "req"
        tagged = TaggedMessage(
            message=message,
            tag=tag,
            request_type=request_type,
            index=self._message_index,
        )
        self._tagged_history.append(tagged)
        self._message_index += 1

        # Store u0 reference for easy access (only first pinned message)
        if is_pinned and self._u0_message is None:
            self._u0_message = tagged

    def set_u0(self, message: HumanMessage, request_type: str = "initialize") -> None:
        """Set the u0 (pinned initial message).

        u0（固定される初期メッセージ）を設定する.

        Args:
            message: The initialize prompt message
            request_type: The request type (default: "initialize")
        """
        self.add_message(message, request_type=request_type, is_pinned=True)

    def get_full_history(self) -> list[BaseMessage]:
        """Get the complete message history for logging.

        ログ用の完全なメッセージ履歴を取得する.

        Returns:
            List of all messages in order
        """
        return [tm.message for tm in self._tagged_history]

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for a text string.

        テキスト文字列のトークン数を推定する.

        Uses a simple heuristic: ~4 characters per token for English,
        ~1.5 characters per token for Japanese (more conservative).

        Args:
            text: The text to estimate tokens for

        Returns:
            Estimated token count
        """
        if not text:
            return 0

        # Count Japanese characters
        jp_chars = sum(1 for c in text if ord(c) > 0x3000)
        en_chars = len(text) - jp_chars

        # Japanese: ~1.5 chars/token, English: ~4 chars/token
        jp_tokens = jp_chars / 1.5
        en_tokens = en_chars / 4.0

        return int(jp_tokens + en_tokens)

    def _estimate_message_tokens(self, message: BaseMessage) -> int:
        """Estimate token count for a message.

        メッセージのトークン数を推定する.

        Args:
            message: The message to estimate tokens for

        Returns:
            Estimated token count
        """
        content = message.content if isinstance(message.content, str) else str(message.content)
        return self._estimate_tokens(content)

    def _get_notice_text(self, omitted_count: int) -> str:
        """Generate the NOTICE text for omitted messages.

        省略されたメッセージ用のNOTICEテキストを生成する.

        Args:
            omitted_count: Number of messages omitted

        Returns:
            Formatted NOTICE string
        """
        if self.notice_language == "jp":
            return self.notice_template_jp.format(n=omitted_count)
        return self.notice_template_en.format(n=omitted_count)

    def _strip_existing_notice(self, content: str) -> str:
        """Remove any existing NOTICE from content to prevent duplication.

        重複防止のため既存のNOTICEを削除する.

        Args:
            content: The message content

        Returns:
            Content with NOTICE removed
        """
        return self.NOTICE_PATTERN.sub("", content).lstrip()

    def _build_message_pairs(
        self,
        messages: list[TaggedMessage],
    ) -> list[MessagePair]:
        """Build Human+AI message pairs from a list of tagged messages.

        タグ付きメッセージのリストからHuman+AIペアを構築する.

        Args:
            messages: List of tagged messages (should be trimmable talk messages)

        Returns:
            List of MessagePair objects
        """
        pairs: list[MessagePair] = []
        i = 0
        while i < len(messages):
            tm = messages[i]
            if isinstance(tm.message, HumanMessage):
                pair = MessagePair(human=tm)
                pair.tokens = self._estimate_message_tokens(tm.message)

                # Look for the next AI message with same request_type
                if i + 1 < len(messages):
                    next_tm = messages[i + 1]
                    if isinstance(next_tm.message, AIMessage) and next_tm.request_type == tm.request_type:
                        pair.ai = next_tm
                        pair.tokens += self._estimate_message_tokens(next_tm.message)
                        i += 1  # Skip the AI message in next iteration

                pairs.append(pair)
            elif isinstance(tm.message, AIMessage):
                # Orphaned AI message (shouldn't happen normally)
                pair = MessagePair(human=TaggedMessage(
                    message=HumanMessage(content=""),
                    tag="req",
                    request_type=tm.request_type,
                    index=tm.index - 1,
                ), ai=tm)
                pair.tokens = self._estimate_message_tokens(tm.message)
                pairs.append(pair)
            i += 1

        return pairs

    def build_inference_messages(self) -> list[BaseMessage]:
        """Build the message list for LLM inference with trimming.

        トリミングを適用したLLM推論用のメッセージリストを構築する.

        This method:
        1. Starts with u0 (pinned, never deleted)
        2. Adds all non-trimmable messages
        3. Trims talk messages as Human+AI pairs from oldest to newest until within budget
        4. Prepends NOTICE to u0 if any messages were omitted (with deduplication)
        5. Logs WARNING if still over budget after trimming all talk

        Returns:
            List of messages ready for LLM inference
        """
        if not self.enabled:
            # If disabled, return raw history
            return self.get_full_history()

        if not self._tagged_history:
            return []

        # Separate pinned, trimmable, and non-trimmable messages
        pinned_messages: list[TaggedMessage] = []
        trimmable_messages: list[TaggedMessage] = []
        non_trimmable_messages: list[TaggedMessage] = []

        for tm in self._tagged_history:
            if tm.tag == "pin":
                pinned_messages.append(tm)
            elif tm.request_type in self.trim_targets:
                trimmable_messages.append(tm)
            else:
                non_trimmable_messages.append(tm)

        # Calculate base token usage (pinned + non-trimmable)
        base_tokens = sum(self._estimate_message_tokens(tm.message) for tm in pinned_messages)
        base_tokens += sum(self._estimate_message_tokens(tm.message) for tm in non_trimmable_messages)

        # Build message pairs for pair-based trimming
        message_pairs = self._build_message_pairs(trimmable_messages)

        # Trim from oldest (front) until within budget
        remaining_budget = self.budget_tokens - base_tokens
        omitted_count = 0
        kept_pairs: list[MessagePair] = []

        if remaining_budget <= 0:
            # Budget already exceeded by base messages
            omitted_count = len(message_pairs)
            logger.warning(
                "Budget exceeded by base messages (pinned + non-trimmable): %d tokens > %d budget. "
                "All %d talk message pairs will be omitted.",
                base_tokens,
                self.budget_tokens,
                omitted_count,
            )
        else:
            # Calculate total trimmable tokens
            total_trimmable_tokens = sum(pair.tokens for pair in message_pairs)

            if total_trimmable_tokens <= remaining_budget:
                # All fit, no trimming needed
                kept_pairs = message_pairs
            else:
                # Need to trim - keep from newest (end) first
                current_tokens = 0
                for pair in reversed(message_pairs):  # Start from newest
                    if current_tokens + pair.tokens <= remaining_budget:
                        kept_pairs.insert(0, pair)  # Insert at front to maintain order
                        current_tokens += pair.tokens
                    else:
                        omitted_count += 1

        # Store stats
        self._last_omitted_count = omitted_count

        # Build final message list
        result: list[BaseMessage] = []
        result_tokens = 0

        # Add u0 with NOTICE if needed
        if pinned_messages:
            u0_tm = pinned_messages[0]
            original_content = (
                u0_tm.message.content
                if isinstance(u0_tm.message.content, str)
                else str(u0_tm.message.content)
            )

            if omitted_count > 0:
                # Strip existing NOTICE first, then prepend new NOTICE
                clean_content = self._strip_existing_notice(original_content)
                notice = self._get_notice_text(omitted_count)
                new_content = f"{notice}\n\n{clean_content}"
                result.append(HumanMessage(content=new_content))
                result_tokens += self._estimate_tokens(new_content)
            else:
                result.append(u0_tm.message)
                result_tokens += self._estimate_message_tokens(u0_tm.message)

            # Add remaining pinned messages (if any)
            for tm in pinned_messages[1:]:
                result.append(tm.message)
                result_tokens += self._estimate_message_tokens(tm.message)

        # Collect kept trimmable messages from pairs
        kept_trimmable: list[TaggedMessage] = []
        for pair in kept_pairs:
            if pair.human.message.content:  # Skip empty placeholders
                kept_trimmable.append(pair.human)
            if pair.ai:
                kept_trimmable.append(pair.ai)

        # Merge non-trimmable and kept trimmable, sorted by index
        remaining = non_trimmable_messages + kept_trimmable
        remaining.sort(key=lambda x: x.index)

        for tm in remaining:
            result.append(tm.message)
            result_tokens += self._estimate_message_tokens(tm.message)

        self._last_inference_tokens = result_tokens

        # Check if still over budget
        if result_tokens > self.budget_tokens:
            logger.warning(
                "Still over budget after trimming all talk: %d tokens > %d budget. "
                "Consider increasing budget or reducing non-trimmable message sizes.",
                result_tokens,
                self.budget_tokens,
            )

        return result

    def get_stats(self) -> dict[str, Any]:
        """Get statistics about the current history state.

        現在の履歴状態に関する統計を取得する.

        Returns:
            Dictionary with history statistics
        """
        total_messages = len(self._tagged_history)
        pinned_count = sum(1 for tm in self._tagged_history if tm.tag == "pin")
        trimmable_count = sum(
            1 for tm in self._tagged_history if tm.request_type in self.trim_targets
        )

        total_tokens = sum(
            self._estimate_message_tokens(tm.message) for tm in self._tagged_history
        )

        return {
            "total_messages": total_messages,
            "pinned_count": pinned_count,
            "trimmable_count": trimmable_count,
            "estimated_total_tokens": total_tokens,
            "budget_tokens": self.budget_tokens,
            # New fields for runtime stats
            "last_omitted_count": self._last_omitted_count,
            "last_inference_tokens": self._last_inference_tokens,
            "has_u0": self.has_u0(),
        }
