"""Module that defines the base class for agents.

エージェントの基底クラスを定義するモジュール.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import yaml
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.language_models.chat_models import BaseChatModel

from aiwolf_nlp_common.packet import Info, Packet, Request, Role, Setting, Status, Talk

from utils.agent_logger import AgentLogger

# 役職名の日本語マッピング
ROLE_NAME_JA: dict[Role, str] = {
    Role.VILLAGER: "村人",
    Role.SEER: "占い師",
    Role.BODYGUARD: "騎士",
    Role.MEDIUM: "霊媒師",
    Role.POSSESSED: "狂人",
    Role.WEREWOLF: "人狼",
}
from utils.stoppable_thread import StoppableThread
from prompt.prompt_manager import PromptManager

P = ParamSpec("P")
T = TypeVar("T")


class Agent:
    """Base class for agents.

    エージェントの基底クラス.
    """

    def __init__(
        self,
        config: dict[str, Any],
        name: str,
        game_id: str,
        role: Role,
    ) -> None:
        """Initialize the agent.

        エージェントの初期化を行う.

        Args:
            config (dict[str, Any]): Configuration dictionary / 設定辞書
            name (str): Agent name / エージェント名
            game_id (str): Game ID / ゲームID
            role (Role): Role / 役職
        """
        self.config = config
        self.agent_name = name
        self.agent_logger = AgentLogger(config, name, game_id)
        self.request: Request | None = None
        self.info: Info | None = None
        self.setting: Setting | None = None
        self.talk_history: list[Talk] = []
        self.whisper_history: list[Talk] = []
        # 今回のパケットで送られてきた履歴（noneモード用）
        self.current_packet_talk_history: list[Talk] = []
        self.current_packet_whisper_history: list[Talk] = []
        self.role = role

        # LLMとの会話履歴（マルチターン用）
        self.llm_message_history: list[BaseMessage] = []

        self.sent_talk_count: int = 0
        self.sent_whisper_count: int = 0
        self.llm_model: BaseChatModel | None = None

        # LLMトークン使用量カウンタ
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.llm_call_count: int = 0

        # リアルタイム料金ファイル出力用
        self._cost_file_path: str | None = None
        self._cost_file_lock: Any = None
        self._cost_model_name: str = ""
        self._cost_pricing: dict[str, float] | None = None

        # 意思決定履歴（divine/guard/vote/attackのLLM応答を保存）
        self.decision_history: dict[str, list[dict[str, Any]]] = {
            "divine": [],
            "guard": [],
            "vote": [],
            "attack": [],
        }

        # 累積イベント履歴（シングルターン形式用）
        self.all_divine_results: list[dict[str, Any]] = []
        self.all_medium_results: list[dict[str, Any]] = []
        self.all_executed: list[dict[str, Any]] = []
        self.all_attacked: list[dict[str, Any]] = []
        self.all_vote_results: list[dict[str, Any]] = []

        # 日ごとの客観サマリー（daily_initializeで生成）
        self.objective_day_summaries: dict[int, str] = {}
        # 日ごとの主観サマリー（daily_initializeで生成）
        self.subjective_day_summaries: dict[int, str] = {}
        # 後方互換性のためのエイリアス（テンプレートで使用）
        self.day_summaries: dict[int, str] = self.objective_day_summaries

        # 日ごとのwhisper客観サマリー（最初のtalkリクエスト時に生成）
        self.objective_whisper_summaries: dict[int, str] = {}
        # 日ごとのwhisper主観サマリー（最初のtalkリクエスト時に生成）
        self.subjective_whisper_summaries: dict[int, str] = {}
        # 後方互換性のためのエイリアス
        self.whisper_summaries: dict[int, str] = self.objective_whisper_summaries

        # realtimeモード用: 当日の暫定サマリー（リクエストごとに書き換え）
        self.current_day_summary: str | None = None
        self.current_whisper_summary: str | None = None

        # 今日トークリクエストを処理したかどうかのフラグ
        self.talk_requested_today: bool = False

        load_dotenv(Path(__file__).parent.joinpath("./../../config/.env"))

        # Load profiles from config/profiles.yml
        self.profiles: dict[str, dict[str, Any]] = {}
        profiles_path = Path(__file__).parent.parent.parent / "config" / "profiles.yml"
        if profiles_path.exists():
            with profiles_path.open(encoding="utf-8") as f:
                profiles_data = yaml.safe_load(f) or {}
            # Convert list to dict keyed by name for easy lookup
            for profile in profiles_data.get("profiles", []):
                self.profiles[profile["name"]] = profile

        # Load naturalization templates
        self.naturalization_templates: dict[str, Any] = {}
        nat_templates_path = (
            Path(__file__).parent.parent.parent / "config" / "prompt" / "naturalization_templates.yml"
        )
        if nat_templates_path.exists():
            with nat_templates_path.open(encoding="utf-8") as f:
                self.naturalization_templates = yaml.safe_load(f) or {}

        # Naturalized profile (generated at initialize)
        self.naturalized_profile: dict[str, str] = {}

        # Initialize Jinja2 environment with blocks directory
        blocks_dir = Path(__file__).parent.parent.parent / "prompts" / "aiwolf" / "blocks"
        self.jinja_env = Environment(
            loader=FileSystemLoader(str(blocks_dir)),
            trim_blocks=True,
            lstrip_blocks=True,
        )

        # Initialize PromptManager if enabled
        self.prompt_manager: PromptManager | None = None
        if config.get("prompt_builder", {}).get("enabled", False):
            self.prompt_manager = PromptManager(
                config=config,
                base_dir=Path(__file__).parent.parent.parent,
            )

    @staticmethod
    def timeout(func: Callable[P, T]) -> Callable[P, T]:
        """Decorator to set action timeout.

        アクションタイムアウトを設定するデコレータ.

        Args:
            func (Callable[P, T]): Function to be decorated / デコレート対象の関数

        Returns:
            Callable[P, T]: Function with timeout functionality / タイムアウト機能を追加した関数
        """

        def _wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            res: T | Exception = Exception("No result")

            def execute_with_timeout() -> None:
                nonlocal res
                try:
                    res = func(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    res = e

            thread = StoppableThread(target=execute_with_timeout)
            thread.start()
            self = args[0] if args else None
            if not isinstance(self, Agent):
                raise TypeError(self, " is not an Agent instance")
            timeout_value = (self.setting.timeout.action if hasattr(self, "setting") and self.setting else 0) // 1000
            if timeout_value > 0:
                thread.join(timeout=timeout_value)
                if thread.is_alive():
                    self.agent_logger.logger.warning(
                        "アクションがタイムアウトしました: %s",
                        self.request,
                    )
                    if bool(self.config["agent"]["kill_on_timeout"]):
                        thread.stop()
                        self.agent_logger.logger.warning(
                            "アクションを強制終了しました: %s",
                            self.request,
                        )
            else:
                thread.join()
            if isinstance(res, Exception):  # type: ignore[arg-type]
                raise res
            return res

        return _wrapper

    def set_packet(self, packet: Packet) -> None:
        """Set packet information.

        パケット情報をセットする.

        Args:
            packet (Packet): Received packet / 受信したパケット
        """
        self.request = packet.request
        if packet.info:
            self.info = packet.info
        if packet.setting:
            self.setting = packet.setting
        # 今回のパケットで送られてきた履歴を保持（noneモード用）
        self.current_packet_talk_history = packet.talk_history if packet.talk_history else []
        self.current_packet_whisper_history = packet.whisper_history if packet.whisper_history else []
        # 蓄積履歴に追加
        if packet.talk_history:
            self.talk_history.extend(packet.talk_history)
        if packet.whisper_history:
            self.whisper_history.extend(packet.whisper_history)
        if self.request == Request.INITIALIZE:
            self.talk_history: list[Talk] = []
            self.whisper_history: list[Talk] = []
            self.llm_message_history: list[BaseMessage] = []
            self.decision_history = {
                "divine": [],
                "guard": [],
                "vote": [],
                "attack": [],
            }
            # 累積イベント履歴もリセット
            self.all_divine_results = []
            self.all_medium_results = []
            self.all_executed = []
            self.all_attacked = []
            self.all_vote_results = []
            # 日ごとのサマリーもリセット
            self.objective_day_summaries = {}
            self.subjective_day_summaries = {}
            self.day_summaries = self.objective_day_summaries
            self.objective_whisper_summaries = {}
            self.subjective_whisper_summaries = {}
            self.whisper_summaries = self.objective_whisper_summaries
            # realtimeモード用の暫定サマリーもリセット
            self.current_day_summary = None
            self.current_whisper_summary = None
            self.talk_requested_today = False
            # 主観サマリーから抽出した次発話の文字数制限
            self.next_utterance_max_chars: int | None = None
        self.agent_logger.logger.debug(packet)

    def get_alive_agents(self) -> list[str]:
        """Get the list of alive agents.

        生存しているエージェントのリストを取得する.

        Returns:
            list[str]: List of alive agent names / 生存エージェント名のリスト
        """
        if not self.info:
            return []
        return [k for k, v in self.info.status_map.items() if v == Status.ALIVE]

    def _get_dead_agents(self) -> list[str]:
        """Get the list of dead agents.

        死亡しているエージェントのリストを取得する.

        Returns:
            list[str]: List of dead agent names / 死亡エージェント名のリスト
        """
        if not self.info:
            return []
        return [k for k, v in self.info.status_map.items() if v == Status.DEAD]

    def _get_fellow_werewolves(self) -> list[str]:
        """Get the list of fellow werewolves (excluding self).

        仲間の人狼のリストを取得する（自分を除く）.

        Note:
            This only returns names when the agent is a werewolf.
            For other roles, role_map only contains the agent's own role,
            so this will return an empty list.

        Returns:
            list[str]: List of fellow werewolf names / 仲間の人狼の名前リスト
        """
        if not self.info or not self.info.role_map:
            return []
        # 自分以外で人狼の役職を持つエージェントを取得
        return [
            agent_name
            for agent_name, role in self.info.role_map.items()
            if role == Role.WEREWOLF and agent_name != self.info.agent
        ]

    def _get_talk_history_today(self) -> list[Talk]:
        """Get talk history for the current day.

        現在の日の発言履歴を取得する.

        Returns:
            list[Talk]: Talk history for today / 今日の発言履歴
        """
        if not self.info:
            return []
        return [t for t in self.talk_history if t.day == self.info.day]

    def _get_talk_history_for_day(self, day: int) -> list[Talk]:
        """Get talk history for a specific day.

        指定した日の発言履歴を取得する.

        Args:
            day (int): The day number / 日番号

        Returns:
            list[Talk]: Talk history for the specified day / 指定日の発言履歴
        """
        return [t for t in self.talk_history if t.day == day]

    def _get_whisper_history_for_day(self, day: int) -> list[Talk]:
        """Get whisper history for a specific day.

        指定した日の囁き履歴を取得する.

        Args:
            day (int): The day number / 日番号

        Returns:
            list[Talk]: Whisper history for the specified day / 指定日の囁き履歴
        """
        return [t for t in self.whisper_history if t.day == day]

    def _get_whisper_history_today(self) -> list[Talk]:
        """Get whisper history for the current day.

        現在の日の囁き履歴を取得する.

        Returns:
            list[Talk]: Whisper history for today / 今日の囁き履歴
        """
        if not self.info:
            return []
        return [t for t in self.whisper_history if t.day == self.info.day]

    def _resolve_env_var(self, value: str) -> str:
        """Resolve environment variable substitution in a string value.

        文字列値内の環境変数置換を解決する.

        Supports format: ${ENV_VAR:-default_value}

        Args:
            value: String value that may contain env var syntax

        Returns:
            str: Resolved string value
        """
        if not isinstance(value, str):
            return str(value)

        if value.startswith("${") and ":-" in value and value.endswith("}"):
            env_var = value[2:value.index(":-")]
            default_value = value[value.index(":-") + 2:-1]
            return os.environ.get(env_var, default_value)

        return value

    def _get_raw_summary_threshold(self) -> str:
        """Get raw summary threshold value from config.

        設定からsummary_thresholdの生の値を取得する.

        Returns:
            str: Raw summary threshold value / 生のサマリー閾値
        """
        history_config = self.config.get("history_config", {})
        threshold = history_config.get("summary_threshold", 1)
        # 環境変数展開を適用
        if isinstance(threshold, str):
            threshold = self._resolve_env_var(threshold)
        return str(threshold)

    def _is_subjective_mode(self) -> bool:
        """Check if subjective summary mode is enabled.

        主観サマリーモードが有効かどうかを確認する.

        Returns:
            bool: True if subjective mode / 主観モードの場合True
        """
        raw = self._get_raw_summary_threshold()
        return "-subjective" in raw.lower()

    def _get_subjective_summary_max_chars(self) -> int:
        """Get max characters for subjective summary.

        主観サマリーの最大文字数を取得する.

        Returns:
            int: Max characters (default: 300) / 最大文字数（デフォルト: 300）
        """
        history_config = self.config.get("history_config", {})
        return int(history_config.get("subjective_summary_max_chars", 300))

    def _get_history_config(self) -> dict[str, Any]:
        """Get and parse history configuration.

        履歴設定を取得してパースする.

        Returns:
            dict[str, Any]: Parsed history configuration with defaults
        """
        raw_config = self.config.get("history_config", {})

        # デフォルト設定
        default_config: dict[str, Any] = {
            "threshold": 1,
            "before_threshold": {
                "range": "all",
                "raw_history": False,
                "objective_summary": True,
                "subjective_summary": False,
            },
            "after_threshold": {
                "raw_history": True,
                "objective_summary": False,
                "subjective_summary": False,
            },
            "realtime_summary": False,
            "subjective_summary_max_chars": 300,
        }

        # 新形式かどうかを判定（before_thresholdキーの存在で判断）
        if "before_threshold" in raw_config:
            # 新形式: ネストされた設定をマージ
            config = default_config.copy()
            config["threshold"] = raw_config.get("threshold", 1)
            config["realtime_summary"] = raw_config.get("realtime_summary", False)
            config["subjective_summary_max_chars"] = raw_config.get(
                "subjective_summary_max_chars", 300
            )

            # before_threshold設定
            before = raw_config.get("before_threshold", {})
            config["before_threshold"] = {
                "range": before.get("range", "all"),
                "raw_history": before.get("raw_history", False),
                "objective_summary": before.get("objective_summary", True),
                "subjective_summary": before.get("subjective_summary", False),
            }

            # after_threshold設定
            after = raw_config.get("after_threshold", {})
            config["after_threshold"] = {
                "raw_history": after.get("raw_history", True),
                "objective_summary": after.get("objective_summary", False),
                "subjective_summary": after.get("subjective_summary", False),
            }

            return config

        # 旧形式: summary_thresholdからの変換（後方互換性）
        threshold = self._get_summary_threshold()
        is_subjective = self._is_subjective_mode()

        if threshold == "none":
            # noneモード: 履歴もサマリーも無効
            return {
                "threshold": 0,
                "before_threshold": {
                    "range": "all",
                    "raw_history": False,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "after_threshold": {
                    "raw_history": False,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "realtime_summary": False,
                "subjective_summary_max_chars": self._get_subjective_summary_max_chars(),
            }
        elif threshold == "raw":
            # rawモード: 全履歴、サマリーなし
            return {
                "threshold": 0,
                "before_threshold": {
                    "range": "all",
                    "raw_history": True,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "after_threshold": {
                    "raw_history": True,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "realtime_summary": False,
                "subjective_summary_max_chars": self._get_subjective_summary_max_chars(),
            }
        elif threshold == "yesterday":
            # yesterdayモード: 前日のみサマリー、当日は履歴
            return {
                "threshold": 1,
                "before_threshold": {
                    "range": 1,  # 前日のみ
                    "raw_history": False,
                    "objective_summary": not is_subjective,
                    "subjective_summary": is_subjective,
                },
                "after_threshold": {
                    "raw_history": True,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "realtime_summary": False,
                "subjective_summary_max_chars": self._get_subjective_summary_max_chars(),
            }
        elif threshold == "realtime":
            # realtimeモード: 当日も暫定サマリー
            return {
                "threshold": 1,
                "before_threshold": {
                    "range": "all",
                    "raw_history": False,
                    "objective_summary": not is_subjective,
                    "subjective_summary": is_subjective,
                },
                "after_threshold": {
                    "raw_history": False,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "realtime_summary": True,
                "subjective_summary_max_chars": self._get_subjective_summary_max_chars(),
            }
        else:
            # 数値モード
            return {
                "threshold": int(threshold),
                "before_threshold": {
                    "range": "all",
                    "raw_history": False,
                    "objective_summary": not is_subjective,
                    "subjective_summary": is_subjective,
                },
                "after_threshold": {
                    "raw_history": True,
                    "objective_summary": False,
                    "subjective_summary": False,
                },
                "realtime_summary": False,
                "subjective_summary_max_chars": self._get_subjective_summary_max_chars(),
            }

    def _get_default_subjective_prompt(self) -> str:
        """Get default subjective summary prompt.

        デフォルトの主観サマリープロンプトを取得する.

        Returns:
            str: Default subjective prompt template / デフォルトの主観プロンプトテンプレート
        """
        max_chars = self._get_subjective_summary_max_chars()
        return f"""あなたは{{{{ info.agent }}}}です。

【Day{{{{ summary_target_day }}}}の会話ログ】
{{% for t in talk_history_for_day -%}}
{{{{ t.agent }}}}: {{{{ t.text }}}}
{{% endfor %}}
{{% if executed_agent_for_day -%}}
※この日の投票で{{{{ executed_agent_for_day }}}}が追放された。
{{%- endif %}}
{{% if attacked_agent_for_day -%}}
※翌朝、{{{{ attacked_agent_for_day }}}}が人狼に襲撃されて死亡した。
{{%- endif %}}

上の会話ログから、{{{{ info.agent }}}}として次の発話を生成するために必要な情報を{max_chars}文字以内でまとめてください。
- 自分に向けられた発言や質問
- 自分が怪しいと思った人物とその理由
- 自分が信頼できると思った人物とその理由
- 次の発話で言及すべき重要な出来事"""

    def _get_default_subjective_whisper_prompt(self) -> str:
        """Get default subjective whisper summary prompt.

        デフォルトの主観whisperサマリープロンプトを取得する.

        Returns:
            str: Default subjective whisper prompt template / デフォルトの主観whisperプロンプトテンプレート
        """
        max_chars = self._get_subjective_summary_max_chars()
        return f"""あなたは{{{{ info.agent }}}}です。

【Day{{{{ summary_target_day }}}}の人狼同士の囁きログ】
{{% for w in whisper_history_for_day -%}}
{{{{ w.agent }}}}: {{{{ w.text }}}}
{{% endfor %}}

上の囁きログから、{{{{ info.agent }}}}として次の発話を生成するために必要な情報を{max_chars}文字以内でまとめてください。
- 仲間から提案された作戦や役割分担
- 襲撃対象の候補とその理由
- 自分が次に主張すべきこと"""

    def _get_summary_threshold(self) -> int | str:
        """Get summary threshold from config.

        設定からサマリー閾値を取得する.
        -subjectiveサフィックスは除去してベースモードを返す.

        Returns:
            int | str: Summary threshold value, "none", "raw", "yesterday", or "realtime" / サマリー閾値、"none"、"raw"、"yesterday"、または"realtime"
        """
        threshold = self._get_raw_summary_threshold()
        # -subjective サフィックスを除去
        if isinstance(threshold, str):
            threshold = threshold.lower().replace("-subjective", "")
        # "none"、"raw"、"yesterday"、"realtime"の場合はそのまま返す
        if isinstance(threshold, str):
            if threshold == "none":
                return "none"
            if threshold == "raw":
                return "raw"
            if threshold == "yesterday":
                return "yesterday"
            if threshold == "realtime":
                return "realtime"
            try:
                threshold = int(threshold)
            except ValueError:
                threshold = 1
        return threshold

    def _is_history_disabled(self) -> bool:
        """Check if history/summary is disabled ("none" mode).

        履歴・サマリーが無効化されているかを確認する.

        Returns:
            bool: True if disabled / 無効化されている場合True
        """
        return self._get_summary_threshold() == "none"

    def _is_realtime_mode(self) -> bool:
        """Check if realtime summary mode is enabled.

        realtimeサマリーモードが有効かどうかを確認する.
        threshold=0の場合、自動的にリアルタイムモードになる.

        Returns:
            bool: True if realtime mode / realtimeモードの場合True
        """
        history_config = self._get_history_config()
        # 後方互換: realtime_summaryフラグがあればそれを使用
        if history_config.get("realtime_summary", False):
            return True
        # threshold=0の場合はリアルタイムモード
        return history_config.get("threshold", 1) == 0

    def _should_generate_realtime_summary(self) -> bool:
        """Check if realtime summary should be generated.

        リアルタイムサマリーを生成すべきかどうかを確認する.
        threshold=0の場合、after_thresholdの設定でサマリー生成を制御する.

        Returns:
            bool: True if realtime summary should be generated
        """
        if not self._is_realtime_mode():
            return False

        history_config = self._get_history_config()
        # 後方互換: realtime_summaryフラグがあれば無条件で生成
        if history_config.get("realtime_summary", False):
            return True
        # threshold=0の場合、after_thresholdのサマリー設定を確認
        after_config = history_config.get("after_threshold", {})
        return after_config.get("objective_summary", False) or after_config.get(
            "subjective_summary", False
        )

    def _is_realtime_subjective_mode(self) -> bool:
        """Check if realtime mode should use subjective summary.

        リアルタイムモードで主観サマリーを使用するかどうかを確認する.

        Returns:
            bool: True if subjective summary should be used in realtime mode
        """
        # 後方互換: 旧形式の-subjectiveモード
        if self._is_subjective_mode():
            return True
        # 新形式: after_threshold.subjective_summaryで判断
        history_config = self._get_history_config()
        after_config = history_config.get("after_threshold", {})
        return after_config.get("subjective_summary", False)

    def _is_single_turn(self) -> bool:
        """Check if single-turn mode is enabled.

        シングルターンモードが有効かどうかを確認する.

        Returns:
            bool: True if single-turn mode / シングルターンモードの場合True
        """
        llm_config = self.config.get("llm", {})
        return llm_config.get("use_single_turn", True)

    def _get_history_start_day(self) -> int:
        """Calculate the starting day for history (non-summarized).

        履歴として渡す開始日を計算する（サマリー化しない範囲）.

        Returns:
            int: The starting day for history / 履歴の開始日
        """
        if not self.info:
            return 0
        current_day = self.info.day
        threshold = self._get_summary_threshold()

        # "none"の場合は履歴なし（未来の日を返すことで空になる）
        if threshold == "none":
            return current_day + 1
        elif threshold == "raw":
            # サマリーなし: 全ての日を履歴として渡す
            return 0
        elif threshold == "yesterday":
            # yesterdayモード: 1と同じく当日のみ履歴
            return current_day
        elif threshold == "realtime":
            # realtimeモード: 当日のみ履歴（それ以前はサマリーで提供）
            return current_day
        else:
            # threshold日前から履歴
            # threshold=1: 当日のみ履歴 (current_day - 0 = current_day)
            # threshold=2: 前日+当日が履歴 (current_day - 1)
            # threshold=3: 2日前から当日まで履歴 (current_day - 2)
            # threshold=4: 3日前から当日まで履歴 (current_day - 3)
            return max(0, current_day - (int(threshold) - 1))

    def _get_before_after_days(self) -> tuple[list[int], list[int]]:
        """Calculate which days are before/after threshold.

        閾値より前の日と後の日を計算する.

        Returns:
            tuple[list[int], list[int]]: (before_days, after_days)
        """
        if not self.info:
            return [], []

        history_config = self._get_history_config()
        current_day = self.info.day
        threshold = history_config.get("threshold", 1)

        # threshold = 0: 当日のみafter（閾値以前なし、リアルタイムモード）
        # threshold = 1: 前日以前がbefore、当日がafter
        # threshold = 2: 2日前以前がbefore、前日+当日がafter

        if threshold == 0:
            # threshold=0: 当日のみafter、before_daysは空（リアルタイムモード）
            before_days = []
            after_days = [current_day]
        else:
            threshold_day = current_day - threshold

            # before_threshold.rangeの処理
            before_config = history_config.get("before_threshold", {})
            before_range = before_config.get("range", "all")

            if before_range == "all":
                # 閾値日より前の全ての日
                before_days = [d for d in range(0, threshold_day + 1)]
            else:
                # 閾値からN日分
                range_days = int(before_range)
                start_day = max(0, threshold_day - range_days + 1)
                before_days = [d for d in range(start_day, threshold_day + 1)]

            # after_days: 閾値日より後〜当日
            after_days = [d for d in range(threshold_day + 1, current_day + 1)]

        return before_days, after_days

    def _get_history_for_prompt(self) -> list[Talk]:
        """Get talk history for prompt based on summary_threshold.

        summary_thresholdに基づいてプロンプト用の発言履歴を取得する.
        後方互換性のため、after_threshold.raw_historyがTrueの場合の履歴を返す.

        Returns:
            list[Talk]: Talk history to include in prompt / プロンプトに含める発言履歴
        """
        if self._is_history_disabled():
            return self.current_packet_talk_history

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        # after_threshold.raw_historyがTrueの場合のみ履歴を返す
        after_config = history_config.get("after_threshold", {})
        if after_config.get("raw_history", True):
            return [t for t in self.talk_history if t.day in after_days]
        return []

    def _get_whisper_history_for_prompt(self) -> list[Talk]:
        """Get whisper history for prompt based on summary_threshold.

        summary_thresholdに基づいてプロンプト用の囁き履歴を取得する.
        後方互換性のため、after_threshold.raw_historyがTrueの場合の履歴を返す.

        Returns:
            list[Talk]: Whisper history to include in prompt / プロンプトに含める囁き履歴
        """
        if self._is_history_disabled():
            return self.current_packet_whisper_history

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("raw_history", True):
            return [t for t in self.whisper_history if t.day in after_days]
        return []

    def _get_before_talk_history(self) -> list[Talk]:
        """Get talk history for before_threshold days.

        閾値以前の日の発言履歴を取得する.

        Returns:
            list[Talk]: Before threshold talk history
        """
        if self._is_history_disabled():
            return []

        history_config = self._get_history_config()
        before_days, _ = self._get_before_after_days()

        before_config = history_config.get("before_threshold", {})
        if before_config.get("raw_history", False):
            return [t for t in self.talk_history if t.day in before_days]
        return []

    def _get_after_talk_history(self) -> list[Talk]:
        """Get talk history for after_threshold days.

        閾値以降の日の発言履歴を取得する.

        Returns:
            list[Talk]: After threshold talk history
        """
        if self._is_history_disabled():
            return self.current_packet_talk_history

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("raw_history", True):
            return [t for t in self.talk_history if t.day in after_days]
        return []

    def _get_before_whisper_history(self) -> list[Talk]:
        """Get whisper history for before_threshold days.

        閾値以前の日の囁き履歴を取得する.

        Returns:
            list[Talk]: Before threshold whisper history
        """
        if self._is_history_disabled():
            return []

        history_config = self._get_history_config()
        before_days, _ = self._get_before_after_days()

        before_config = history_config.get("before_threshold", {})
        if before_config.get("raw_history", False):
            return [t for t in self.whisper_history if t.day in before_days]
        return []

    def _get_after_whisper_history(self) -> list[Talk]:
        """Get whisper history for after_threshold days.

        閾値以降の日の囁き履歴を取得する.

        Returns:
            list[Talk]: After threshold whisper history
        """
        if self._is_history_disabled():
            return self.current_packet_whisper_history

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("raw_history", True):
            return [t for t in self.whisper_history if t.day in after_days]
        return []

    def _get_summaries_for_prompt(self) -> dict[int, str]:
        """Get day summaries for prompt based on summary_threshold.

        summary_thresholdに基づいてプロンプト用の日サマリーを取得する.
        後方互換性のため、before_thresholdの客観サマリーを返す.

        Returns:
            dict[int, str]: Day summaries to include in prompt / プロンプトに含める日サマリー
        """
        if self._is_history_disabled():
            return {}

        # before_thresholdの客観サマリーを返す（後方互換性）
        before_objective = self._get_before_objective_summaries()
        return before_objective

    def _get_before_objective_summaries(self) -> dict[int, str]:
        """Get objective summaries for before_threshold days.

        閾値以前の日の客観サマリーを取得する.

        Returns:
            dict[int, str]: Before threshold objective summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        before_days, _ = self._get_before_after_days()

        before_config = history_config.get("before_threshold", {})
        if before_config.get("objective_summary", True):
            return {
                day: summary
                for day, summary in self.objective_day_summaries.items()
                if day in before_days
            }
        return {}

    def _get_before_subjective_summaries(self) -> dict[int, str]:
        """Get subjective summaries for before_threshold days.

        閾値以前の日の主観サマリーを取得する.

        Returns:
            dict[int, str]: Before threshold subjective summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        before_days, _ = self._get_before_after_days()

        before_config = history_config.get("before_threshold", {})
        if before_config.get("subjective_summary", False):
            return {
                day: summary
                for day, summary in self.subjective_day_summaries.items()
                if day in before_days
            }
        return {}

    def _get_after_objective_summaries(self) -> dict[int, str]:
        """Get objective summaries for after_threshold days.

        閾値以降の日の客観サマリーを取得する.

        Returns:
            dict[int, str]: After threshold objective summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("objective_summary", False):
            return {
                day: summary
                for day, summary in self.objective_day_summaries.items()
                if day in after_days
            }
        return {}

    def _get_after_subjective_summaries(self) -> dict[int, str]:
        """Get subjective summaries for after_threshold days.

        閾値以降の日の主観サマリーを取得する.

        Returns:
            dict[int, str]: After threshold subjective summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("subjective_summary", False):
            return {
                day: summary
                for day, summary in self.subjective_day_summaries.items()
                if day in after_days
            }
        return {}

    def _get_before_objective_whisper_summaries(self) -> dict[int, str]:
        """Get objective whisper summaries for before_threshold days.

        閾値以前の日の客観whisperサマリーを取得する.

        Returns:
            dict[int, str]: Before threshold objective whisper summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        before_days, _ = self._get_before_after_days()

        before_config = history_config.get("before_threshold", {})
        if before_config.get("objective_summary", True):
            return {
                day: summary
                for day, summary in self.objective_whisper_summaries.items()
                if day in before_days
            }
        return {}

    def _get_before_subjective_whisper_summaries(self) -> dict[int, str]:
        """Get subjective whisper summaries for before_threshold days.

        閾値以前の日の主観whisperサマリーを取得する.

        Returns:
            dict[int, str]: Before threshold subjective whisper summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        before_days, _ = self._get_before_after_days()

        before_config = history_config.get("before_threshold", {})
        if before_config.get("subjective_summary", False):
            return {
                day: summary
                for day, summary in self.subjective_whisper_summaries.items()
                if day in before_days
            }
        return {}

    def _get_after_objective_whisper_summaries(self) -> dict[int, str]:
        """Get objective whisper summaries for after_threshold days.

        閾値以降の日の客観whisperサマリーを取得する.

        Returns:
            dict[int, str]: After threshold objective whisper summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("objective_summary", False):
            return {
                day: summary
                for day, summary in self.objective_whisper_summaries.items()
                if day in after_days
            }
        return {}

    def _get_after_subjective_whisper_summaries(self) -> dict[int, str]:
        """Get subjective whisper summaries for after_threshold days.

        閾値以降の日の主観whisperサマリーを取得する.

        Returns:
            dict[int, str]: After threshold subjective whisper summaries
        """
        if self._is_history_disabled():
            return {}

        history_config = self._get_history_config()
        _, after_days = self._get_before_after_days()

        after_config = history_config.get("after_threshold", {})
        if after_config.get("subjective_summary", False):
            return {
                day: summary
                for day, summary in self.subjective_whisper_summaries.items()
                if day in after_days
            }
        return {}

    def _extract_sentence_openers(
        self, talks: list[Talk], max_openers: int = 5, opener_length: int = 5
    ) -> list[str]:
        """Extract sentence openers from talk history.

        発言履歴から語り出し（先頭opener_length文字）を抽出する.

        Args:
            talks: List of Talk objects to analyze
            max_openers: Maximum number of openers to return
            opener_length: Character length for each opener (default: 5)

        Returns:
            list[str]: List of sentence openers (most recent first)
        """
        openers: list[str] = []
        seen: set[str] = set()

        # 最新の発言から順に処理
        for talk in reversed(talks):
            text = talk.text.strip()
            if not text:
                continue

            # 先頭opener_length文字を抽出
            opener = text[:opener_length]

            # 短すぎる語り出しは除外
            if len(opener) < 3:
                continue

            # 重複を避ける（正規化して比較）
            normalized = opener.lower()
            if normalized not in seen:
                seen.add(normalized)
                openers.append(opener)

            if len(openers) >= max_openers:
                break

        return openers

    def _get_my_sentence_openers(self, max_talks: int = 3) -> list[str]:
        """Get sentence openers from own recent talks and whispers.

        自分の直近の発言（talk・whisper両方）から語り出しを抽出する.

        Args:
            max_talks: Maximum number of recent talks to consider

        Returns:
            list[str]: List of own sentence openers
        """
        if not self.info:
            return []

        my_talks = [t for t in self.talk_history if t.agent == self.info.agent]
        my_whispers = [t for t in self.whisper_history if t.agent == self.info.agent]
        all_my_utterances = my_talks + my_whispers
        # 直近max_talks件に制限
        recent_utterances = all_my_utterances[-max_talks:] if all_my_utterances else []
        return self._extract_sentence_openers(recent_utterances, max_openers=max_talks)

    def _get_others_sentence_openers(self, max_talks: int = 5) -> list[str]:
        """Get sentence openers from others' recent talks and whispers.

        他者の直近の発言（talk・whisper両方）から語り出しを抽出する.

        Args:
            max_talks: Maximum number of recent talks to consider

        Returns:
            list[str]: List of others' sentence openers
        """
        if not self.info:
            return []

        others_talks = [t for t in self.talk_history if t.agent != self.info.agent]
        others_whispers = [t for t in self.whisper_history if t.agent != self.info.agent]
        all_others_utterances = others_talks + others_whispers
        # 直近max_talks件に制限
        recent_utterances = all_others_utterances[-max_talks:] if all_others_utterances else []
        return self._extract_sentence_openers(recent_utterances, max_openers=max_talks)

    def _get_high_frequency_words(
        self, min_count: int = 2, max_words: int = 10, min_length: int = 2
    ) -> list[tuple[str, int]]:
        """Extract high-frequency words from own talk history.

        自分の発言履歴から使用頻度の高い語彙を抽出する.

        Args:
            min_count: Minimum occurrence count to include
            max_words: Maximum number of words to return
            min_length: Minimum word length to consider

        Returns:
            list[tuple[str, int]]: List of (word, count) tuples sorted by frequency
        """
        if not self.info:
            return []

        # 自分の発言を収集
        my_texts = [t.text for t in self.talk_history if t.agent == self.info.agent]
        if not my_texts:
            return []

        # 語彙をカウント
        word_counter: Counter[str] = Counter()

        # 除外するストップワード（助詞、助動詞、一般的すぎる語彙）
        stop_words = {
            "の", "は", "が", "を", "に", "で", "と", "も", "や", "か",
            "な", "だ", "です", "ます", "た", "て", "し", "する", "れる",
            "ない", "ある", "いる", "この", "その", "あの", "どの",
            "こと", "もの", "これ", "それ", "あれ", "どれ",
            "私", "僕", "俺", "君", "あなた", "彼", "彼女",
            "思う", "思い", "考え", "から", "けど", "でも", "ので",
            "よう", "ように", "という", "ということ", "とか", "って",
            "ね", "よ", "わ", "さ", "まあ", "えっと", "うん",
        }

        for text in my_texts:
            # 簡易的な単語分割（日本語は難しいので、主に連続するひらがな・カタカナ・漢字を抽出）
            # より精密にするにはMeCabなどを使う
            words = re.findall(r"[一-龥ぁ-んァ-ン]+", text)
            for word in words:
                if len(word) >= min_length and word not in stop_words:
                    word_counter[word] += 1

        # 頻度でソートして返す
        frequent_words = [
            (word, count)
            for word, count in word_counter.most_common()
            if count >= min_count
        ][:max_words]

        return frequent_words

    def _extract_recent_opinions(self, max_items: int = 10) -> list[str]:
        """Extract recent opinions from talk history.

        直近の発言から意見を抽出する.

        Args:
            max_items: Maximum number of opinions to extract / 抽出する意見の最大数

        Returns:
            list[str]: List of extracted opinions / 抽出された意見のリスト
        """
        if not self.info:
            return []

        today_talks = self._get_talk_history_today()
        if not today_talks:
            return []

        # 意見を示すパターン（「〜と思う」「〜べき」「〜だろう」「〜はず」など）
        opinion_patterns = [
            r".{5,}(?:と思う|と思います|と考える|と考えます)",
            r".{5,}(?:べきだ|べきです|べきじゃない)",
            r".{5,}(?:だろう|でしょう|かもしれない|かもしれません)",
            r".{5,}(?:はずだ|はずです|に違いない)",
            r".{5,}(?:気がする|印象|感じ)",
            r".{5,}(?:怪しい|疑わしい|信用できない|信じられない)",
            r".{5,}(?:だと見て|ではないか)",
        ]

        opinions: list[str] = []
        seen_texts: set[str] = set()

        # 直近の発言から逆順で処理
        for talk in reversed(today_talks):
            if len(opinions) >= max_items:
                break

            text = talk.text.strip()
            if not text or text in seen_texts:
                continue

            for pattern in opinion_patterns:
                match = re.search(pattern, text)
                if match:
                    # マッチした部分を意見として抽出
                    opinion = match.group(0)
                    if opinion not in seen_texts:
                        opinions.append(f"{talk.agent}: {opinion}")
                        seen_texts.add(opinion)
                        seen_texts.add(text)
                    break

        return opinions[:max_items]

    def _extract_recent_questions(self, max_items: int = 10) -> list[str]:
        """Extract recent questions from talk history.

        直近の発言から質問を抽出する.

        Args:
            max_items: Maximum number of questions to extract / 抽出する質問の最大数

        Returns:
            list[str]: List of extracted questions / 抽出された質問のリスト
        """
        if not self.info:
            return []

        today_talks = self._get_talk_history_today()
        if not today_talks:
            return []

        # 質問を示すパターン
        question_patterns = [
            r".{3,}[？?]",
            r".{3,}(?:ですか|ますか|だろうか|でしょうか)",
            r"(?:誰|だれ|何|なに|どう|どこ|いつ|なぜ|どうして|どちら).{2,}",
        ]

        questions: list[str] = []
        seen_texts: set[str] = set()

        # 直近の発言から逆順で処理
        for talk in reversed(today_talks):
            if len(questions) >= max_items:
                break

            text = talk.text.strip()
            if not text or text in seen_texts:
                continue

            for pattern in question_patterns:
                match = re.search(pattern, text)
                if match:
                    # マッチした部分を質問として抽出
                    question = match.group(0)
                    if question not in seen_texts:
                        questions.append(f"{talk.agent}: {question}")
                        seen_texts.add(question)
                        seen_texts.add(text)
                    break

        return questions[:max_items]

    def _get_responded_to(self) -> str | None:
        """Get the talk that should be responded to.

        応答すべき発言を取得する。優先順位:
        1. 自分の名前が含まれている発言の中で一番新しいもの
        2. 「？」が含まれている発言の中で一番新しいもの
        3. 直前の発話

        Returns:
            str | None: The talk to respond to, or None if no talks exist
        """
        if not self.info:
            return None

        today_talks = self._get_talk_history_today()
        if not today_talks:
            return None

        # 自分以外の発言のみを対象とする
        others_talks = [t for t in today_talks if t.agent != self.info.agent]
        if not others_talks:
            return None

        my_name = self.info.agent

        # 1. 自分の名前が含まれている発言を逆順で探す
        for talk in reversed(others_talks):
            if my_name in talk.text:
                return f"{talk.agent}: {talk.text}"

        # 2. 「？」が含まれている発言を逆順で探す
        for talk in reversed(others_talks):
            if "？" in talk.text or "?" in talk.text:
                return f"{talk.agent}: {talk.text}"

        # 3. 直前の発話
        last_talk = others_talks[-1]
        return f"{last_talk.agent}: {last_talk.text}"

    def _build_context_variables(self) -> dict[str, Any]:
        """Build context variables for template rendering.

        テンプレートレンダリング用のコンテキスト変数を構築する.

        Returns:
            dict[str, Any]: Context variables / コンテキスト変数
        """
        # 役職人数マップを日本語に変換
        role_num_map_ja: dict[str, int] = {}
        if self.setting and self.setting.role_num_map:
            for role, count in self.setting.role_num_map.items():
                role_name = ROLE_NAME_JA.get(role, role.value)
                role_num_map_ja[role_name] = count

        return {
            "info": self.info,
            "setting": self.setting,
            "talk_history": self.talk_history,
            "whisper_history": self.whisper_history,
            "role": self.role,
            "role_name_ja": ROLE_NAME_JA.get(self.role, self.role.value),
            "sent_talk_count": self.sent_talk_count,
            "sent_whisper_count": self.sent_whisper_count,
            "profiles": self.profiles,
            "decision_history": self.decision_history,
            # 累積イベント情報
            "all_divine_results": self.all_divine_results,
            "all_medium_results": self.all_medium_results,
            "all_executed": self.all_executed,
            "all_attacked": self.all_attacked,
            "all_vote_results": self.all_vote_results,
            # 日ごとのサマリー（全て）- 後方互換性
            "day_summaries": self.objective_day_summaries,
            "objective_day_summaries": self.objective_day_summaries,
            "subjective_day_summaries": self.subjective_day_summaries,
            # whisperサマリー（全て）
            "whisper_summaries": self.objective_whisper_summaries,
            "objective_whisper_summaries": self.objective_whisper_summaries,
            "subjective_whisper_summaries": self.subjective_whisper_summaries,
            # 今日のwhisperサマリー（存在する場合）- 後方互換性
            "whisper_summary_today": (
                self.objective_whisper_summaries.get(self.info.day) if self.info else None
            ),
            # realtimeモード用: 当日の暫定サマリー
            "current_day_summary": self.current_day_summary,
            "current_whisper_summary": self.current_whisper_summary,
            # realtimeモードかどうか
            "is_realtime_mode": self._is_realtime_mode(),
            # 派生情報
            "dead_agents": self._get_dead_agents(),
            "talk_history_today": self._get_talk_history_today(),
            # 後方互換性のための変数
            "talk_history_for_prompt": self._get_history_for_prompt(),
            "whisper_history_for_prompt": self._get_whisper_history_for_prompt(),
            "day_summaries_for_prompt": self._get_summaries_for_prompt(),
            "history_start_day": self._get_history_start_day(),
            # 履歴設定
            "history_config": self._get_history_config(),
            # before_threshold用変数
            "before_talk_history": self._get_before_talk_history(),
            "before_whisper_history": self._get_before_whisper_history(),
            "before_objective_summaries": self._get_before_objective_summaries(),
            "before_subjective_summaries": self._get_before_subjective_summaries(),
            "before_objective_whisper_summaries": self._get_before_objective_whisper_summaries(),
            "before_subjective_whisper_summaries": self._get_before_subjective_whisper_summaries(),
            # after_threshold用変数
            "after_talk_history": self._get_after_talk_history(),
            "after_whisper_history": self._get_after_whisper_history(),
            "after_objective_summaries": self._get_after_objective_summaries(),
            "after_subjective_summaries": self._get_after_subjective_summaries(),
            "after_objective_whisper_summaries": self._get_after_objective_whisper_summaries(),
            "after_subjective_whisper_summaries": self._get_after_subjective_whisper_summaries(),
            # 役職人数マップ（日本語）
            "role_num_map_ja": role_num_map_ja,
            # prompt_builder.active_conditionから設定を取得
            "intensity": (
                self.prompt_manager.active_condition.get("intensity", "len")
                if self.prompt_manager and isinstance(self.prompt_manager.active_condition, dict)
                else "len"
            ),
            # 主観サマリーの最大文字数
            "subjective_summary_max_chars": self._get_subjective_summary_max_chars(),
            # 主観サマリーから抽出した次発話の文字数制限（constraints用）
            # Noneの場合はデフォルトで200を使用
            "max_chars": self.next_utterance_max_chars or 200,
            "formatting": (
                self.prompt_manager.active_condition.get("formatting", "F1")
                if self.prompt_manager and isinstance(self.prompt_manager.active_condition, dict)
                else "F1"
            ),
            "order": (
                self.prompt_manager.active_condition.get("order", "O1")
                if self.prompt_manager and isinstance(self.prompt_manager.active_condition, dict)
                else "O1"
            ),
            # 仲間の人狼の名前リスト（自分以外）
            "fellow_werewolves": self._get_fellow_werewolves(),
            # 自然言語化されたプロフィール
            "naturalized_profile": self.naturalized_profile,
            # 自然言語化カテゴリのラベル
            "naturalization_labels": self.naturalization_templates.get("category_labels", {}),
            # 語り出し重複回避用の変数
            "my_sentence_openers": self._get_my_sentence_openers(),
            "others_sentence_openers": self._get_others_sentence_openers(),
            "high_frequency_words": self._get_high_frequency_words(),
            # 直近の意見・質問（重複回避用）
            "recent_opinions": self._extract_recent_opinions(),
            "recent_questions": self._extract_recent_questions(),
            # 応答すべき発言
            "responded_to": self._get_responded_to(),
            # whisperのタイミング判別用（False=トーク前戦略, True=トーク後襲撃相談）
            "talk_requested_today": self.talk_requested_today,
        }

    def _render_template(self, prompt_template: str, context: dict[str, Any]) -> str:
        """Render prompt template with Jinja2 include support.

        Jinja2のincludeをサポートしたプロンプトテンプレートをレンダリングする.

        Args:
            prompt_template: The prompt template string
            context: Context variables for rendering

        Returns:
            str: Rendered prompt
        """
        template = self.jinja_env.from_string(prompt_template)
        return template.render(**context).strip()

    def _invoke_llm(self, messages: list[BaseMessage]) -> str:
        """Invoke LLM and track token usage.

        LLMを呼び出し、トークン使用量を追跡する.

        Args:
            messages: Messages to send to LLM / LLMに送信するメッセージ

        Returns:
            str: LLM response text / LLMの応答テキスト
        """
        if self.llm_model is None:
            raise ValueError("LLM is not initialized")

        result: AIMessage = self.llm_model.invoke(messages)
        self.llm_call_count += 1

        usage = getattr(result, "usage_metadata", None)
        if usage:
            self.total_input_tokens += usage.get("input_tokens", 0)
            self.total_output_tokens += usage.get("output_tokens", 0)
        else:
            self.agent_logger.logger.debug("usage_metadata not available for this LLM response")

        self._update_cost_file()

        content = result.content
        if isinstance(content, list):
            return "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        return str(content)

    def _update_cost_file(self) -> None:
        """Update the real-time cost tracking JSON file.

        リアルタイム料金追跡JSONファイルを更新する.
        """
        if self._cost_file_path is None or self._cost_file_lock is None:
            return

        self._cost_file_lock.acquire()
        try:
            cost_path = Path(self._cost_file_path)
            if cost_path.exists():
                with open(self._cost_file_path) as f:
                    data = json.load(f)
            else:
                cost_path.parent.mkdir(parents=True, exist_ok=True)
                data = {
                    "model": self._cost_model_name,
                    "pricing_per_1m_tokens": {
                        "input_usd": self._cost_pricing["input"] if self._cost_pricing else None,
                        "output_usd": self._cost_pricing["output"] if self._cost_pricing else None,
                    },
                    "agents": {},
                    "total": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "llm_calls": 0,
                        "cost_usd": 0.0,
                    },
                }

            input_tokens = self.total_input_tokens
            output_tokens = self.total_output_tokens
            cost_usd = 0.0
            if self._cost_pricing:
                cost_usd = (
                    (input_tokens / 1_000_000) * self._cost_pricing["input"]
                    + (output_tokens / 1_000_000) * self._cost_pricing["output"]
                )

            data["agents"][self.agent_name] = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "llm_calls": self.llm_call_count,
                "cost_usd": round(cost_usd, 6),
            }

            # total を再計算
            total_input = 0
            total_output = 0
            total_calls = 0
            total_cost = 0.0
            for agent_data in data["agents"].values():
                total_input += agent_data["input_tokens"]
                total_output += agent_data["output_tokens"]
                total_calls += agent_data["llm_calls"]
                total_cost += agent_data["cost_usd"]

            data["total"] = {
                "input_tokens": total_input,
                "output_tokens": total_output,
                "total_tokens": total_input + total_output,
                "llm_calls": total_calls,
                "cost_usd": round(total_cost, 6),
            }

            with open(self._cost_file_path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        finally:
            self._cost_file_lock.release()

    def _get_token_usage(self) -> dict[str, Any]:
        """Get token usage statistics.

        トークン使用量の統計を返す.

        Returns:
            dict: Token usage statistics / トークン使用量の統計
        """
        return {
            "agent_name": self.agent_name,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "llm_calls": self.llm_call_count,
        }

    def _send_message_to_llm(self, request: Request | None) -> str | None:
        """Send message to LLM and get response (single-turn).

        LLMにメッセージを送信して応答を取得する（single-turn）.

        Args:
            request (Request | None): The request type to process / 処理するリクエストタイプ

        Returns:
            str | None: LLM response or None if error occurred / LLMの応答またはエラー時はNone
        """
        if request is None:
            return None

        request_key = request.lower()

        # Use PromptBuilder if enabled for this request type (e.g., "talk")
        if self.prompt_manager and request_key in self.prompt_manager.targets:
            prompt_template = self.prompt_manager.get_template(request_key)
            if prompt_template is None:
                # Fallback to config if builder returns None
                if request_key not in self.config["prompt"]:
                    return None
                prompt_template = self.config["prompt"][request_key]
        else:
            if request_key not in self.config["prompt"]:
                return None
            prompt_template = self.config["prompt"][request_key]

        if float(self.config["llm"]["sleep_time"]) > 0:
            sleep(float(self.config["llm"]["sleep_time"]))

        # Build context and render template
        context = self._build_context_variables()
        context["request"] = request_key  # instruction.jinja用にリクエストタイプを追加
        prompt = self._render_template(prompt_template, context)
        if self.llm_model is None:
            self.agent_logger.logger.error("LLM is not initialized")
            return None
        try:
            human_message = HumanMessage(content=prompt)

            if self._is_single_turn():
                # Single-turn: invoke LLM with only the current message
                response = self._invoke_llm([human_message])
                self.agent_logger.logger.info(["LLM", prompt, response])
            else:
                # Multi-turn: invoke LLM with conversation history
                self.llm_message_history.append(human_message)
                response = self._invoke_llm(self.llm_message_history)
                self.llm_message_history.append(AIMessage(content=response))
                # マルチターンの場合も同じ形式でログ（送った全履歴, 応答）
                full_messages = [
                    {"role": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
                    for m in self.llm_message_history[:-1]  # 応答は別で記録するので除外
                ]
                self.agent_logger.logger.info(["LLM", full_messages, response])
        except Exception:
            self.agent_logger.logger.exception("Failed to send message to LLM")
            return None
        else:
            return response

    @timeout
    def name(self) -> str:
        """Return response to name request.

        名前リクエストに対する応答を返す.

        Returns:
            str: Agent name / エージェント名
        """
        return self.agent_name

    def initialize(self) -> None:
        """Perform initialization for game start request.

        ゲーム開始リクエストに対する初期化処理を行う.
        """
        if self.info is None:
            return

        model_type = str(self.config["llm"]["type"])
        match model_type:
            case "openai":
                openai_config = self.config["openai"]
                # Build kwargs for ChatOpenAI
                openai_init_kwargs: dict[str, Any] = {
                    "model": str(openai_config["model"]),
                    "temperature": float(openai_config["temperature"]),
                    "top_p": float(openai_config.get("top_p", 1.0)),
                    "api_key": SecretStr(os.environ["OPENAI_API_KEY"]),
                }
                # Add reasoning parameter directly if specified (for o1/o3 models)
                if "reasoning" in openai_config:
                    openai_init_kwargs["reasoning"] = openai_config["reasoning"]
                self.llm_model = ChatOpenAI(**openai_init_kwargs)
            case "google":
                google_config = self.config["google"]
                self.llm_model = ChatGoogleGenerativeAI(
                    model=str(google_config["model"]),
                    temperature=float(google_config["temperature"]),
                    top_p=float(google_config.get("top_p", 1.0)),
                    vertexai=True,
                )
            case "ollama":
                ollama_config = self.config["ollama"]
                self.llm_model = ChatOllama(
                    model=str(ollama_config["model"]),
                    temperature=float(ollama_config["temperature"]),
                    top_p=float(ollama_config.get("top_p", 1.0)),
                    base_url=str(ollama_config["base_url"]),
                )
            case "claude":
                claude_config = self.config["claude"]
                claude_kwargs = {
                    "model_name": str(claude_config["model"]),
                    "timeout": None,
                    "stop": None,
                    "api_key": SecretStr(os.environ["CLAUDE_API_KEY"]),
                }
                if "top_p" in claude_config:
                    claude_kwargs["top_p"] = float(claude_config["top_p"])
                else:
                    claude_kwargs["temperature"] = float(claude_config["temperature"])
                self.llm_model = ChatAnthropic(**claude_kwargs)
            case _:
                raise ValueError(model_type, "Unknown LLM type")
        self.llm_model = self.llm_model
        if not self._is_single_turn():
            self._send_message_to_llm(self.request)

        # Generate naturalized profile if enabled
        self._generate_naturalized_profile()

    def _generate_naturalized_profile(self) -> None:
        """Generate naturalized profile descriptions from psychological_profile.

        psychological_profileの各指標をLLMで自然言語化する.
        失敗時はnaturalized_profileを空のままにし、従来のpersonalityを使用する.
        """
        nat_config = self.config.get("naturalization", {})
        if not nat_config.get("enabled", False):
            return

        if self.info is None or self.llm_model is None:
            return

        # Get profile for current agent
        agent_name = self.info.agent
        profile = self.profiles.get(agent_name, {})
        psych_profile = profile.get("psychological_profile", {})

        if not psych_profile:
            self.agent_logger.logger.debug(
                f"No psychological_profile found for {agent_name}, skipping naturalization"
            )
            return

        # Get enabled categories
        categories_config = nat_config.get("categories", {})
        enabled_categories = {
            k: v for k, v in categories_config.items() if v is True
        }

        if not enabled_categories:
            return

        # Build prompt from template
        combined_prompt_template = self.naturalization_templates.get("combined_prompt", "")
        if not combined_prompt_template:
            self.agent_logger.logger.warning("No combined_prompt template found")
            return

        try:
            # Prepare context for template rendering
            context = {
                "name": agent_name,
                "age": profile.get("age", "不明"),
                "gender": profile.get("gender", "不明"),
                "personality": profile.get("personality", ""),
                "disc_type": psych_profile.get("disc_type", ""),
                "big_five": psych_profile.get("big_five", {}),
                "liwc_targets": psych_profile.get("liwc_targets", {}),
                "bales_ipa": {
                    "high": psych_profile.get("bales_ipa", {}).get("high", []),
                    "low": psych_profile.get("bales_ipa", {}).get("low", []),
                },
                "aristotle": psych_profile.get("aristotle", ""),
                "belbin": psych_profile.get("belbin", ""),
                # New indicators
                "need_for_uniqueness": psych_profile.get("need_for_uniqueness", {}),
                "cognitive_style": psych_profile.get("cognitive_style", {}),
                "conversation_style": psych_profile.get("conversation_style", {}),
                "categories": enabled_categories,
            }

            # Render the prompt template
            template = self.jinja_env.from_string(combined_prompt_template)
            prompt = template.render(**context)

            # Call LLM
            response_text = self._invoke_llm([HumanMessage(content=prompt)])

            # Parse YAML from response
            self.naturalized_profile = self._parse_naturalization_response(
                response_text, enabled_categories
            )

            self.agent_logger.logger.info(
                f"Generated naturalized profile for {agent_name}: "
                f"{list(self.naturalized_profile.keys())}"
            )
            # Log each naturalized profile entry for detailed tracking
            for category, description in self.naturalized_profile.items():
                self.agent_logger.logger.info(
                    f"[NaturalizedProfile] {category}: {description}"
                )

        except Exception as e:
            self.agent_logger.logger.warning(
                f"Failed to generate naturalized profile: {e}. "
                "Falling back to default personality."
            )
            self.naturalized_profile = {}

    def _parse_naturalization_response(
        self, response_text: str, enabled_categories: dict[str, bool]
    ) -> dict[str, str]:
        """Parse YAML response from naturalization LLM call.

        自然言語化LLM呼び出しのYAMLレスポンスをパースする.

        Args:
            response_text: LLM response text
            enabled_categories: Dict of enabled category names

        Returns:
            Dict mapping category name to naturalized description
        """
        import re

        result: dict[str, str] = {}

        # Extract YAML block from response (may be wrapped in ```yaml ... ```)
        yaml_match = re.search(r"```yaml\s*(.*?)\s*```", response_text, re.DOTALL)
        if yaml_match:
            yaml_text = yaml_match.group(1)
        else:
            # Try to parse the whole response as YAML
            yaml_text = response_text

        # Convert literal \n to actual newlines (LLM sometimes returns escaped newlines)
        yaml_text = yaml_text.replace("\\n", "\n")

        try:
            parsed = yaml.safe_load(yaml_text)
            if isinstance(parsed, dict):
                for category in enabled_categories:
                    if category in parsed and parsed[category]:
                        # Clean up the value (remove leading/trailing whitespace)
                        value = str(parsed[category]).strip()
                        result[category] = value
        except yaml.YAMLError as e:
            self.agent_logger.logger.warning(f"Failed to parse YAML response: {e}")
            # Try simple regex extraction as fallback
            for category in enabled_categories:
                pattern = rf"{category}:\s*\|?\s*\n?\s*(.+?)(?=\n[a-z_]+:|$)"
                match = re.search(pattern, yaml_text, re.DOTALL | re.IGNORECASE)
                if match:
                    result[category] = match.group(1).strip()

        return result

    def daily_initialize(self) -> None:
        """Perform processing for daily initialization request.

        昼開始リクエストに対する処理を行う.
        """
        if not self.info:
            return

        # 今日のトークリクエスト処理フラグをリセット
        self.talk_requested_today = False

        # 前日の占い結果をdecision_historyに反映
        if self.info.divine_result:
            for entry in self.decision_history["divine"]:
                if entry["day"] == self.info.day - 1 and "result" not in entry:
                    entry["result"] = self.info.divine_result.result
                    break

        # 累積イベント情報を収集
        # 占い結果を追加
        if self.info.divine_result:
            self.all_divine_results.append({
                "day": self.info.day - 1,
                "target": self.info.divine_result.target,
                "result": self.info.divine_result.result,
            })

        # 霊媒結果を追加
        if self.info.medium_result:
            self.all_medium_results.append({
                "day": self.info.day - 1,
                "target": self.info.medium_result.target,
                "result": self.info.medium_result.result,
            })

        # 追放結果を追加
        if self.info.executed_agent:
            self.all_executed.append({
                "day": self.info.day - 1,
                "agent": self.info.executed_agent,
            })

        # 襲撃結果を追加
        if self.info.attacked_agent:
            self.all_attacked.append({
                "day": self.info.day - 1,
                "agent": self.info.attacked_agent,
            })

        # 投票結果を追加
        if self.info.vote_list:
            votes = [{"voter": v.agent, "target": v.target} for v in self.info.vote_list]
            self.all_vote_results.append({
                "day": self.info.day - 1,
                "votes": votes,
            })

        # 前日のサマリーを生成・確定
        previous_day = self.info.day - 1
        history_config = self._get_history_config()

        if history_config.get("realtime_summary", False):
            # realtimeモード: 暫定サマリーを確定
            if previous_day >= 0:
                # 暫定サマリーがあれば確定（客観サマリーとして保存）
                if self.current_day_summary:
                    self.objective_day_summaries[previous_day] = self.current_day_summary
                    self.agent_logger.logger.info(
                        ["CONFIRM_DAY_SUMMARY", previous_day, self.current_day_summary]
                    )
                if self.current_whisper_summary:
                    self.objective_whisper_summaries[previous_day] = self.current_whisper_summary
                    self.agent_logger.logger.info(
                        ["CONFIRM_WHISPER_SUMMARY", previous_day, self.current_whisper_summary]
                    )
            # 暫定サマリーをクリア（新しい日用）
            self.current_day_summary = None
            self.current_whisper_summary = None
        else:
            # 従来モード: 前日のサマリーを生成
            if previous_day >= 0:
                self._generate_day_summary(previous_day)

        if not self._is_single_turn():
            self._send_message_to_llm(self.request)

    def _generate_day_summary(self, day: int) -> None:
        """Generate summary for a specific day using LLM.

        指定した日のサマリーをLLMを使用して生成する.
        設定に応じて客観・主観の両方を生成する.

        Args:
            day (int): The day number to summarize / サマリーを生成する日番号
        """
        if not self.info:
            return

        # 指定日の発言履歴を取得
        talk_history_for_day = self._get_talk_history_for_day(day)

        # 発言がない場合はサマリーを生成しない
        if not talk_history_for_day:
            return

        history_config = self._get_history_config()

        # dayがbefore_thresholdに含まれるかafter_thresholdに含まれるかを判定
        before_days, after_days = self._get_before_after_days()

        # どちらの設定を使うか判定
        if day in before_days:
            config_section = history_config.get("before_threshold", {})
        elif day in after_days:
            config_section = history_config.get("after_threshold", {})
        else:
            # どちらにも含まれない場合（通常はない）、before_thresholdを使用
            config_section = history_config.get("before_threshold", {})

        generate_objective = config_section.get("objective_summary", False)
        generate_subjective = config_section.get("subjective_summary", False)

        # サマリー生成用の共通コンテキストを構築
        context = self._build_context_variables()
        context["summary_target_day"] = day
        context["talk_history_for_day"] = talk_history_for_day
        context["whisper_history_for_day"] = self._get_whisper_history_for_day(day)

        # 指定日の結果情報を追加
        context["executed_agent_for_day"] = next(
            (e["agent"] for e in self.all_executed if e["day"] == day), None
        )
        context["attacked_agent_for_day"] = next(
            (a["agent"] for a in self.all_attacked if a["day"] == day), None
        )
        context["vote_result_for_day"] = next(
            (v["votes"] for v in self.all_vote_results if v["day"] == day), None
        )
        context["divine_result_for_day"] = next(
            (d for d in self.all_divine_results if d["day"] == day), None
        )

        # 客観サマリーを生成
        if generate_objective and day not in self.objective_day_summaries:
            self._generate_objective_summary(day, talk_history_for_day, context)

        # 主観サマリーを生成
        if generate_subjective and day not in self.subjective_day_summaries:
            self._generate_subjective_summary(day, talk_history_for_day, context)

    def _generate_objective_summary(
        self, day: int, talk_history_for_day: list[Talk], context: dict[str, Any]
    ) -> None:
        """Generate objective summary for a specific day.

        客観サマリーを生成する.

        Args:
            day: The day number
            talk_history_for_day: Talk history for the day
            context: Context variables for template rendering
        """
        prompt_template = self.config.get("prompt", {}).get("daily_summary")
        if not prompt_template:
            return

        try:
            prompt = self._render_template(prompt_template, context)
            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for objective summary")
                return

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            if response:
                self.objective_day_summaries[day] = response.strip()
                self.agent_logger.llm(f"objective_day_summary_day{day}", prompt, response)
            else:
                fallback = "\n".join([f"{t.agent}: {t.text}" for t in talk_history_for_day])
                self.objective_day_summaries[day] = fallback
                self.agent_logger.logger.warning(
                    "Day %d objective summary returned empty, using fallback", day
                )
        except Exception:
            fallback = "\n".join([f"{t.agent}: {t.text}" for t in talk_history_for_day])
            self.objective_day_summaries[day] = fallback
            self.agent_logger.logger.exception(
                "Failed to generate day %d objective summary, using fallback", day
            )

    def _generate_subjective_summary(
        self, day: int, talk_history_for_day: list[Talk], context: dict[str, Any]
    ) -> None:
        """Generate subjective summary for a specific day.

        主観サマリーを生成する.

        Args:
            day: The day number
            talk_history_for_day: Talk history for the day
            context: Context variables for template rendering
        """
        prompt_template = self.config.get("prompt", {}).get("daily_summary_subjective")
        if not prompt_template:
            prompt_template = self._get_default_subjective_prompt()

        try:
            prompt = self._render_template(prompt_template, context)
            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for subjective summary")
                return

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            if response:
                self.subjective_day_summaries[day] = response.strip()
                self.agent_logger.llm(f"subjective_day_summary_day{day}", prompt, response)
                # 「短」「中」「長」から次発話の文字数制限を抽出
                self._extract_utterance_length_from_summary(response)
            else:
                fallback = "\n".join([f"{t.agent}: {t.text}" for t in talk_history_for_day])
                self.subjective_day_summaries[day] = fallback
                self.agent_logger.logger.warning(
                    "Day %d subjective summary returned empty, using fallback", day
                )
        except Exception:
            fallback = "\n".join([f"{t.agent}: {t.text}" for t in talk_history_for_day])
            self.subjective_day_summaries[day] = fallback
            self.agent_logger.logger.exception(
                "Failed to generate day %d subjective summary, using fallback", day
            )

    def _extract_utterance_length_from_summary(self, summary: str) -> None:
        """Extract next utterance length from subjective summary.

        主観サマリーから次発話の文字数制限を抽出する.
        「短(〜50字)」「中(〜150字)」「長(〜250字)」のパターンを検出.

        Args:
            summary: The subjective summary text from LLM
        """
        # 「短」「中」「長」のパターンを検出
        # LLMの出力は「短」「中」「長」または「短(〜50字)」などの形式
        if re.search(r"短|短\s*\(|短\s*（", summary):
            self.next_utterance_max_chars = 50
            self.agent_logger.logger.debug("Extracted utterance length: 短 (50字)")
        elif re.search(r"中|中\s*\(|中\s*（", summary):
            self.next_utterance_max_chars = 150
            self.agent_logger.logger.debug("Extracted utterance length: 中 (150字)")
        elif re.search(r"長|長\s*\(|長\s*（", summary):
            self.next_utterance_max_chars = 250
            self.agent_logger.logger.debug("Extracted utterance length: 長 (250字)")
        else:
            # パターンが見つからない場合はデフォルト値を維持（Noneのまま）
            self.agent_logger.logger.debug(
                "Could not extract utterance length from summary, using default"
            )

    def _generate_whisper_summary(self, day: int) -> None:
        """Generate whisper summary for a specific day using LLM.

        指定した日のwhisperサマリーをLLMを使用して生成する.
        設定に応じて客観・主観の両方を生成する.

        Args:
            day (int): The day number to summarize / サマリーを生成する日番号
        """
        if not self.info:
            return

        # 指定日のwhisper履歴を取得
        whisper_history_for_day = self._get_whisper_history_for_day(day)

        # whisperがない場合はサマリーを生成しない
        if not whisper_history_for_day:
            return

        history_config = self._get_history_config()

        # dayがbefore_thresholdに含まれるかafter_thresholdに含まれるかを判定
        before_days, after_days = self._get_before_after_days()

        # どちらの設定を使うか判定
        if day in before_days:
            config_section = history_config.get("before_threshold", {})
        elif day in after_days:
            config_section = history_config.get("after_threshold", {})
        else:
            config_section = history_config.get("before_threshold", {})

        generate_objective = config_section.get("objective_summary", False)
        generate_subjective = config_section.get("subjective_summary", False)

        # サマリー生成用の共通コンテキストを構築
        context = self._build_context_variables()
        context["summary_target_day"] = day
        context["whisper_history_for_day"] = whisper_history_for_day

        # 客観whisperサマリーを生成
        if generate_objective and day not in self.objective_whisper_summaries:
            self._generate_objective_whisper_summary(day, whisper_history_for_day, context)

        # 主観whisperサマリーを生成
        if generate_subjective and day not in self.subjective_whisper_summaries:
            self._generate_subjective_whisper_summary(day, whisper_history_for_day, context)

    def _generate_objective_whisper_summary(
        self, day: int, whisper_history_for_day: list[Talk], context: dict[str, Any]
    ) -> None:
        """Generate objective whisper summary for a specific day.

        客観whisperサマリーを生成する.
        """
        prompt_template = self.config.get("prompt", {}).get("whisper_summary")
        if not prompt_template:
            return

        try:
            prompt = self._render_template(prompt_template, context)
            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for objective whisper summary")
                return

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            if response:
                self.objective_whisper_summaries[day] = response.strip()
                self.agent_logger.llm(f"objective_whisper_summary_day{day}", prompt, response)
            else:
                fallback = "\n".join([f"{t.agent}: {t.text}" for t in whisper_history_for_day])
                self.objective_whisper_summaries[day] = fallback
                self.agent_logger.logger.warning(
                    "Day %d objective whisper summary returned empty, using fallback", day
                )
        except Exception:
            fallback = "\n".join([f"{t.agent}: {t.text}" for t in whisper_history_for_day])
            self.objective_whisper_summaries[day] = fallback
            self.agent_logger.logger.exception(
                "Failed to generate day %d objective whisper summary, using fallback", day
            )

    def _generate_subjective_whisper_summary(
        self, day: int, whisper_history_for_day: list[Talk], context: dict[str, Any]
    ) -> None:
        """Generate subjective whisper summary for a specific day.

        主観whisperサマリーを生成する.
        """
        prompt_template = self.config.get("prompt", {}).get("whisper_summary_subjective")
        if not prompt_template:
            prompt_template = self._get_default_subjective_whisper_prompt()

        try:
            prompt = self._render_template(prompt_template, context)
            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for subjective whisper summary")
                return

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            if response:
                self.subjective_whisper_summaries[day] = response.strip()
                self.agent_logger.llm(f"subjective_whisper_summary_day{day}", prompt, response)
            else:
                fallback = "\n".join([f"{t.agent}: {t.text}" for t in whisper_history_for_day])
                self.subjective_whisper_summaries[day] = fallback
                self.agent_logger.logger.warning(
                    "Day %d subjective whisper summary returned empty, using fallback", day
                )
        except Exception:
            fallback = "\n".join([f"{t.agent}: {t.text}" for t in whisper_history_for_day])
            self.subjective_whisper_summaries[day] = fallback
            self.agent_logger.logger.exception(
                "Failed to generate day %d subjective whisper summary, using fallback", day
            )

    def _generate_realtime_day_summary(self) -> None:
        """Generate realtime summary for the current day's talk history.

        当日のtalk履歴のリアルタイムサマリーを生成する（暫定サマリー）.
        リクエストごとに毎回ゼロから生成し、前回の暫定サマリーは破棄される.
        threshold=0の場合、after_threshold.objective_summaryまたは
        after_threshold.subjective_summaryがTrueの場合のみ生成する.
        """
        if not self.info:
            return

        # サマリー生成が必要かどうかを確認
        if not self._should_generate_realtime_summary():
            self.current_day_summary = None
            return

        # 当日の発言履歴を取得
        talk_history_today = self._get_talk_history_today()

        # 発言がない場合は暫定サマリーをクリア
        if not talk_history_today:
            self.current_day_summary = None
            return

        # プロンプトテンプレートの選択（主観モード対応）
        if self._is_realtime_subjective_mode():
            prompt_key = "daily_summary_subjective"
            default_prompt = self._get_default_subjective_prompt()
        else:
            prompt_key = "daily_summary"
            default_prompt = None

        prompt_template = self.config.get("prompt", {}).get(prompt_key)
        if not prompt_template and default_prompt:
            prompt_template = default_prompt
        elif not prompt_template:
            return

        # サマリー生成用のコンテキストを構築
        context = self._build_context_variables()
        context["summary_target_day"] = self.info.day
        context["talk_history_for_day"] = talk_history_today
        context["whisper_history_for_day"] = self._get_whisper_history_today()

        # 当日はまだ結果情報がない（投票中のため）のでNoneを設定
        context["executed_agent_for_day"] = None
        context["attacked_agent_for_day"] = None
        context["vote_result_for_day"] = None
        context["divine_result_for_day"] = None

        try:
            prompt = self._render_template(prompt_template, context)
            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for realtime summary generation")
                return

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            if response:
                self.current_day_summary = response.strip()
                self.agent_logger.llm(
                    f"realtime_day_summary_day{self.info.day}", prompt, response
                )
            else:
                # 失敗時は発言履歴をそのまま保持（フォールバック）
                self.current_day_summary = "\n".join(
                    [f"{t.agent}: {t.text}" for t in talk_history_today]
                )
                self.agent_logger.logger.warning(
                    "Realtime day summary generation returned empty, using fallback",
                )
        except Exception:
            # エラー時も発言履歴をそのまま保持（フォールバック）
            self.current_day_summary = "\n".join(
                [f"{t.agent}: {t.text}" for t in talk_history_today]
            )
            self.agent_logger.logger.exception(
                "Failed to generate realtime day summary, using fallback",
            )

    def _generate_realtime_whisper_summary(self) -> None:
        """Generate realtime summary for the current day's whisper history.

        当日のwhisper履歴のリアルタイムサマリーを生成する（暫定サマリー）.
        リクエストごとに毎回ゼロから生成し、前回の暫定サマリーは破棄される.
        threshold=0の場合、after_threshold.objective_summaryまたは
        after_threshold.subjective_summaryがTrueの場合のみ生成する.
        """
        if not self.info:
            return

        # サマリー生成が必要かどうかを確認
        if not self._should_generate_realtime_summary():
            self.current_whisper_summary = None
            return

        # 当日のwhisper履歴を取得
        whisper_history_today = self._get_whisper_history_today()

        # whisperがない場合は暫定サマリーをクリア
        if not whisper_history_today:
            self.current_whisper_summary = None
            return

        # プロンプトテンプレートの選択（主観モード対応）
        if self._is_realtime_subjective_mode():
            prompt_key = "whisper_summary_subjective"
            default_prompt = self._get_default_subjective_whisper_prompt()
        else:
            prompt_key = "whisper_summary"
            default_prompt = None

        prompt_template = self.config.get("prompt", {}).get(prompt_key)
        if not prompt_template and default_prompt:
            prompt_template = default_prompt
        elif not prompt_template:
            return

        # サマリー生成用のコンテキストを構築
        context = self._build_context_variables()
        context["summary_target_day"] = self.info.day
        context["whisper_history_for_day"] = whisper_history_today

        try:
            prompt = self._render_template(prompt_template, context)
            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for realtime whisper summary generation")
                return

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            if response:
                self.current_whisper_summary = response.strip()
                self.agent_logger.llm(
                    f"realtime_whisper_summary_day{self.info.day}", prompt, response
                )
            else:
                # 失敗時はwhisper履歴をそのまま保持（フォールバック）
                self.current_whisper_summary = "\n".join(
                    [f"{t.agent}: {t.text}" for t in whisper_history_today]
                )
                self.agent_logger.logger.warning(
                    "Realtime whisper summary generation returned empty, using fallback",
                )
        except Exception:
            # エラー時もwhisper履歴をそのまま保持（フォールバック）
            self.current_whisper_summary = "\n".join(
                [f"{t.agent}: {t.text}" for t in whisper_history_today]
            )
            self.agent_logger.logger.exception(
                "Failed to generate realtime whisper summary, using fallback",
            )

    def _execute_utterance_planning(self, request_type: str) -> dict[str, Any] | None:
        """Execute utterance planning before talk/whisper.

        talk/whisper前に発話プランニングを実行する.

        Args:
            request_type: "talk" or "whisper"

        Returns:
            dict with planning results or None if failed.
            Keys: approach, length, feeling, desire, utterance (optional)
        """
        prompt_template = self.config.get("prompt", {}).get("utterance_planning")
        if not prompt_template:
            self.agent_logger.logger.warning("utterance_planning prompt not found in config")
            return None

        try:
            context = self._build_context_variables()
            context["request"] = request_type
            prompt = self._render_template(prompt_template, context)

            if self.llm_model is None:
                self.agent_logger.logger.error("LLM is not initialized for utterance planning")
                return None

            human_message = HumanMessage(content=prompt)
            response = self._invoke_llm([human_message])

            self.agent_logger.llm(f"utterance_planning_{request_type}", prompt, response)

            if not response:
                return None

            # Parse YAML from response
            return self._parse_planning_yaml(response)
        except Exception:
            self.agent_logger.logger.exception("Failed to execute utterance planning")
            return None

    def _parse_planning_yaml(self, response: str) -> dict[str, Any] | None:
        """Parse YAML output from utterance planning.

        utterance_planningのYAML出力をパースする.

        Args:
            response: LLM response containing YAML

        Returns:
            Parsed dict or None if failed
        """
        # Extract YAML block from markdown code fence
        yaml_match = re.search(r"```yaml\s*(.*?)\s*```", response, re.DOTALL)
        if yaml_match:
            yaml_content = yaml_match.group(1)
        else:
            # Try to parse entire response as YAML
            yaml_content = response

        try:
            result = yaml.safe_load(yaml_content)
            if isinstance(result, dict):
                return result
        except yaml.YAMLError:
            self.agent_logger.logger.warning("Failed to parse planning YAML: %s", yaml_content)
        return None

    def _send_message_to_llm_with_planning(
        self, request: Request | None, planning_result: dict[str, Any] | None
    ) -> str | None:
        """Send message to LLM with planning context.

        プランニング結果をコンテキストに含めてLLMにメッセージを送信する.

        Args:
            request: The request type
            planning_result: Planning result dict to inject into context

        Returns:
            LLM response or None
        """
        if request is None:
            return None

        request_key = request.lower()

        # Get prompt template
        if self.prompt_manager and request_key in self.prompt_manager.targets:
            prompt_template = self.prompt_manager.get_template(request_key)
            if prompt_template is None:
                if request_key not in self.config["prompt"]:
                    return None
                prompt_template = self.config["prompt"][request_key]
        else:
            if request_key not in self.config["prompt"]:
                return None
            prompt_template = self.config["prompt"][request_key]

        if float(self.config["llm"]["sleep_time"]) > 0:
            sleep(float(self.config["llm"]["sleep_time"]))

        # Build context and inject planning results
        context = self._build_context_variables()
        context["request"] = request_key
        if planning_result:
            context["planning_approach"] = planning_result.get("approach")
            context["planning_intention"] = planning_result.get("intention")
            context["planning_length"] = planning_result.get("length")
            context["planning_feeling"] = planning_result.get("feeling")
            context["planning_desire"] = planning_result.get("desire")
            # Update max_chars based on planning length
            length_map = {"短": 30, "中": 100, "長": 200}
            if planning_result.get("length") in length_map:
                context["max_chars"] = length_map[planning_result["length"]]

        prompt = self._render_template(prompt_template, context)
        if self.llm_model is None:
            self.agent_logger.logger.error("LLM is not initialized")
            return None
        try:
            human_message = HumanMessage(content=prompt)

            if self._is_single_turn():
                response = self._invoke_llm([human_message])
                self.agent_logger.logger.info(["LLM", prompt, response])
            else:
                self.llm_message_history.append(human_message)
                response = self._invoke_llm(self.llm_message_history)
                self.llm_message_history.append(AIMessage(content=response))
                full_messages = [
                    {"role": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
                    for m in self.llm_message_history[:-1]
                ]
                self.agent_logger.logger.info(["LLM", full_messages, response])
        except Exception:
            self.agent_logger.logger.exception("Failed to send message to LLM")
            return None
        else:
            return response

    def whisper(self) -> str:
        """Return response to whisper request.

        囁きリクエストに対する応答を返す.

        Returns:
            str: Whisper message / 囁きメッセージ
        """
        # realtimeモードの場合、暫定サマリーを生成
        if self._is_realtime_mode():
            self._generate_realtime_day_summary()
            self._generate_realtime_whisper_summary()

        # 発話プランニングを実行
        planning_result = self._execute_utterance_planning("whisper")

        if planning_result:
            approach = planning_result.get("approach", "")
            # exit → "over"を返す
            if approach == "exit":
                self.agent_logger.logger.info(["PLANNING_EXIT", "whisper", planning_result])
                self.sent_whisper_count = len(self.whisper_history)
                return "over"
            # emotion_only → utteranceを返す
            if approach == "emotion_only":
                utterance = planning_result.get("utterance", "")
                if utterance:
                    self.agent_logger.logger.info(["PLANNING_EMOTION_ONLY", "whisper", utterance])
                    self.sent_whisper_count = len(self.whisper_history)
                    return utterance
                # utteranceが空の場合はフォールバック

        # プランニング結果を含めてtalk/whisperプロンプトを呼び出す
        response = self._send_message_to_llm_with_planning(self.request, planning_result)
        self.sent_whisper_count = len(self.whisper_history)
        return response or ""

    def talk(self) -> str:
        """Return response to talk request.

        トークリクエストに対する応答を返す.

        Returns:
            str: Talk message / 発言メッセージ
        """
        # realtimeモードの場合、暫定サマリーを生成
        if self._is_realtime_mode():
            self._generate_realtime_day_summary()
            self._generate_realtime_whisper_summary()
        else:
            # 従来モード: 今日の最初のtalkリクエストかつ、今日whisper履歴がある場合、whisperサマリーを生成
            if self.info and not self.talk_requested_today:
                has_whisper_today = bool(self._get_whisper_history_today())
                if has_whisper_today:
                    self._generate_whisper_summary(self.info.day)
        self.talk_requested_today = True

        # 発話プランニングを実行
        planning_result = self._execute_utterance_planning("talk")

        if planning_result:
            approach = planning_result.get("approach", "")
            # exit → "over"を返す
            if approach == "exit":
                self.agent_logger.logger.info(["PLANNING_EXIT", "talk", planning_result])
                self.sent_talk_count = len(self.talk_history)
                return "over"
            # emotion_only → utteranceを返す
            if approach == "emotion_only":
                utterance = planning_result.get("utterance", "")
                if utterance:
                    self.agent_logger.logger.info(["PLANNING_EMOTION_ONLY", "talk", utterance])
                    self.sent_talk_count = len(self.talk_history)
                    return utterance
                # utteranceが空の場合はフォールバック

        # プランニング結果を含めてtalk/whisperプロンプトを呼び出す
        response = self._send_message_to_llm_with_planning(self.request, planning_result)
        self.sent_talk_count = len(self.talk_history)
        return response or ""

    def daily_finish(self) -> None:
        """Perform processing for daily finish request.

        昼終了リクエストに対する処理を行う.
        """
        pass

    def _extract_decision_target(self, response: str | None, action: str) -> str | None:
        """Extract target agent name from JSON CoT response.

        JSON CoT形式のレスポンスからターゲットエージェント名を抽出する.

        Args:
            response: LLM response string / LLMのレスポンス文字列
            action: Action type for logging (vote/divine/guard/attack)

        Returns:
            str | None: Extracted agent name, or None if extraction failed
        """
        if not response:
            return None

        # 1. ```json ... ``` フェンスからJSONパース
        fence_match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
        if fence_match:
            try:
                data = json.loads(fence_match.group(1))
                reason = data.get("reason", "")
                target = data.get("target", "")
                if reason:
                    self.agent_logger.logger.info(
                        "[%s] reason: %s", action, reason
                    )
                if target:
                    return str(target).strip()
            except (json.JSONDecodeError, AttributeError):
                pass

        # 2. フェンスなしの "target": "名前" を正規表現で抽出
        target_match = re.search(r'"target"\s*:\s*"([^"]+)"', response)
        if target_match:
            reason_match = re.search(r'"reason"\s*:\s*"([^"]+)"', response)
            if reason_match:
                self.agent_logger.logger.info(
                    "[%s] reason: %s", action, reason_match.group(1)
                )
            return target_match.group(1).strip()

        # 3. フォールバック: 生レスポンスをそのまま返す
        return response.strip() or None

    def divine(self) -> str:
        """Return response to divine request.

        占いリクエストに対する応答を返す.

        Returns:
            str: Agent name to divine / 占い対象のエージェント名
        """
        response = self._send_message_to_llm(self.request)
        target = self._extract_decision_target(response, "divine")
        alive_agents = self.get_alive_agents()
        if not target or target not in alive_agents:
            target = random.choice(alive_agents)  # noqa: S311
        # decision_historyに保存
        if self.info:
            self.decision_history["divine"].append({
                "day": self.info.day,
                "target": target,
            })
        return target

    def guard(self) -> str:
        """Return response to guard request.

        護衛リクエストに対する応答を返す.

        Returns:
            str: Agent name to guard / 護衛対象のエージェント名
        """
        response = self._send_message_to_llm(self.request)
        target = self._extract_decision_target(response, "guard")
        alive_agents = self.get_alive_agents()
        if not target or target not in alive_agents:
            target = random.choice(alive_agents)  # noqa: S311
        # decision_historyに保存
        if self.info:
            self.decision_history["guard"].append({
                "day": self.info.day,
                "target": target,
            })
        return target

    def vote(self) -> str:
        """Return response to vote request.

        投票リクエストに対する応答を返す.

        Returns:
            str: Agent name to vote / 投票対象のエージェント名
        """
        response = self._send_message_to_llm(self.request)
        target = self._extract_decision_target(response, "vote")
        alive_agents = self.get_alive_agents()
        if not target or target not in alive_agents:
            target = random.choice(alive_agents)  # noqa: S311
        # decision_historyに保存
        if self.info:
            self.decision_history["vote"].append({
                "day": self.info.day,
                "target": target,
            })
        return target

    def attack(self) -> str:
        """Return response to attack request.

        襲撃リクエストに対する応答を返す.

        Returns:
            str: Agent name to attack / 襲撃対象のエージェント名
        """
        response = self._send_message_to_llm(self.request)
        target = self._extract_decision_target(response, "attack")
        alive_agents = self.get_alive_agents()
        if not target or target not in alive_agents:
            target = random.choice(alive_agents)  # noqa: S311
        # decision_historyに保存
        if self.info:
            self.decision_history["attack"].append({
                "day": self.info.day,
                "target": target,
            })
        return target

    def finish(self) -> None:
        """Perform processing for game finish request.

        ゲーム終了リクエストに対する処理を行う.
        """
        usage = self._get_token_usage()
        self.agent_logger.logger.info(
            "Token usage for %s: input=%d, output=%d, total=%d, calls=%d",
            usage["agent_name"],
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
            usage["llm_calls"],
        )

    @timeout
    def action(self) -> str | None:  # noqa: C901, PLR0911
        """Execute action according to request type.

        リクエストの種類に応じたアクションを実行する.

        Returns:
            str | None: Action result string or None / アクションの結果文字列またはNone
        """
        match self.request:
            case Request.NAME:
                return self.name()
            case Request.TALK:
                return self.talk()
            case Request.WHISPER:
                return self.whisper()
            case Request.VOTE:
                return self.vote()
            case Request.DIVINE:
                return self.divine()
            case Request.GUARD:
                return self.guard()
            case Request.ATTACK:
                return self.attack()
            case Request.INITIALIZE:
                self.initialize()
            case Request.DAILY_INITIALIZE:
                self.daily_initialize()
            case Request.DAILY_FINISH:
                self.daily_finish()
            case Request.FINISH:
                self.finish()
            case _:
                pass
        return None
