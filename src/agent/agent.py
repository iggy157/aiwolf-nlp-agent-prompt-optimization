"""Module that defines the base class for agents.

エージェントの基底クラスを定義するモジュール.
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import yaml
from dotenv import load_dotenv
from jinja2 import Template
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import BaseMessage

from aiwolf_nlp_common.packet import Info, Packet, Request, Role, Setting, Status, Talk

from utils.agent_logger import AgentLogger
from utils.stoppable_thread import StoppableThread
from prompt.prompt_manager import PromptManager
from prompt.history_manager import HistoryManager

if TYPE_CHECKING:
    from collections.abc import Callable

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
        self.role = role

        self.sent_talk_count: int = 0
        self.sent_whisper_count: int = 0
        self.llm_model: BaseChatModel | None = None
        self.llm_message_history: list[BaseMessage] = []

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

        # Initialize PromptManager if enabled
        self.prompt_manager: PromptManager | None = None
        if config.get("prompt_builder", {}).get("enabled", False):
            self.prompt_manager = PromptManager(
                config=config,
                base_dir=Path(__file__).parent.parent.parent,
            )

        # Initialize HistoryManager for AgentBench-style message management
        self.history_manager = HistoryManager(config)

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
        if packet.talk_history:
            self.talk_history.extend(packet.talk_history)
        if packet.whisper_history:
            self.whisper_history.extend(packet.whisper_history)
        if self.request == Request.INITIALIZE:
            self.talk_history: list[Talk] = []
            self.whisper_history: list[Talk] = []
            self.llm_message_history: list[BaseMessage] = []
            self.history_manager.reset()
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

    def _send_message_to_llm(self, request: Request | None) -> str | None:
        """Send message to LLM and get response.

        LLMにメッセージを送信して応答を取得する.

        HistoryManagerが有効な場合:
        - u0（initialize）はpinned（固定）としてタグ付け
        - talkメッセージはトリム対象
        - 予算超過時はtalkのみ削除しNOTICEをu0に追記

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
        key = {
            "info": self.info,
            "setting": self.setting,
            "talk_history": self.talk_history,
            "whisper_history": self.whisper_history,
            "role": self.role,
            "sent_talk_count": self.sent_talk_count,
            "sent_whisper_count": self.sent_whisper_count,
            "profiles": self.profiles,
        }
        template: Template = Template(prompt_template)
        prompt = template.render(**key).strip()
        if self.llm_model is None:
            self.agent_logger.logger.error("LLM is not initialized")
            return None
        try:
            human_message = HumanMessage(content=prompt)

            # Use HistoryManager if enabled
            if self.history_manager.enabled:
                # Handle u0 (initialize) specially
                if request_key == "initialize":
                    if not self.history_manager.has_u0():
                        # First initialize: set as u0 (pinned)
                        self.history_manager.set_u0(human_message, request_type="initialize")
                    else:
                        # Subsequent initialize: treat as normal (non-pinned)
                        self.history_manager.add_message(
                            message=human_message,
                            request_type=request_key,
                            is_pinned=False,
                        )
                else:
                    # Normal message: add without pinning
                    self.history_manager.add_message(
                        message=human_message,
                        request_type=request_key,
                        is_pinned=False,
                    )

                # Build inference messages with trimming
                inference_messages = self.history_manager.build_inference_messages()

                # Invoke LLM with trimmed messages
                response = (self.llm_model | StrOutputParser()).invoke(inference_messages)

                # Add AI response to history
                ai_message = AIMessage(content=response)
                self.history_manager.add_message(
                    message=ai_message,
                    request_type=request_key,
                    is_pinned=False,
                )

                # Also maintain legacy history for compatibility
                self.llm_message_history.append(human_message)
                self.llm_message_history.append(ai_message)
            else:
                # Legacy behavior: use simple message history
                self.llm_message_history.append(human_message)
                response = (self.llm_model | StrOutputParser()).invoke(self.llm_message_history)
                self.llm_message_history.append(AIMessage(content=response))

            self.agent_logger.logger.info(["LLM", prompt, response])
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
                openai_kwargs: dict[str, Any] = {}
                # Add reasoning parameter if specified (for o1/o3 models)
                if "reasoning" in openai_config:
                    openai_kwargs["reasoning"] = openai_config["reasoning"]
                self.llm_model = ChatOpenAI(
                    model=str(openai_config["model"]),
                    temperature=float(openai_config["temperature"]),
                    top_p=float(openai_config.get("top_p", 1.0)),
                    api_key=SecretStr(os.environ["OPENAI_API_KEY"]),
                    model_kwargs=openai_kwargs if openai_kwargs else None,
                )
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
                self.llm_model = ChatAnthropic(
                    model_name=str(claude_config["model"]),
                    temperature=float(claude_config["temperature"]),
                    top_p=float(claude_config.get("top_p", 1.0)),
                    timeout=None,
                    stop=None,
                    api_key=SecretStr(os.environ["CLAUDE_API_KEY"]),
                )
            case _:
                raise ValueError(model_type, "Unknown LLM type")
        self.llm_model = self.llm_model
        self._send_message_to_llm(self.request)

    def daily_initialize(self) -> None:
        """Perform processing for daily initialization request.

        昼開始リクエストに対する処理を行う.
        """
        self._send_message_to_llm(self.request)

    def whisper(self) -> str:
        """Return response to whisper request.

        囁きリクエストに対する応答を返す.

        Returns:
            str: Whisper message / 囁きメッセージ
        """
        response = self._send_message_to_llm(self.request)
        self.sent_whisper_count = len(self.whisper_history)
        return response or ""

    def talk(self) -> str:
        """Return response to talk request.

        トークリクエストに対する応答を返す.

        Returns:
            str: Talk message / 発言メッセージ
        """
        response = self._send_message_to_llm(self.request)
        self.sent_talk_count = len(self.talk_history)
        return response or ""

    def daily_finish(self) -> None:
        """Perform processing for daily finish request.

        昼終了リクエストに対する処理を行う.
        """
        self._send_message_to_llm(self.request)

    def divine(self) -> str:
        """Return response to divine request.

        占いリクエストに対する応答を返す.

        Returns:
            str: Agent name to divine / 占い対象のエージェント名
        """
        return self._send_message_to_llm(self.request) or random.choice(  # noqa: S311
            self.get_alive_agents(),
        )

    def guard(self) -> str:
        """Return response to guard request.

        護衛リクエストに対する応答を返す.

        Returns:
            str: Agent name to guard / 護衛対象のエージェント名
        """
        return self._send_message_to_llm(self.request) or random.choice(  # noqa: S311
            self.get_alive_agents(),
        )

    def vote(self) -> str:
        """Return response to vote request.

        投票リクエストに対する応答を返す.

        Returns:
            str: Agent name to vote / 投票対象のエージェント名
        """
        return self._send_message_to_llm(self.request) or random.choice(  # noqa: S311
            self.get_alive_agents(),
        )

    def attack(self) -> str:
        """Return response to attack request.

        襲撃リクエストに対する応答を返す.

        Returns:
            str: Agent name to attack / 襲撃対象のエージェント名
        """
        return self._send_message_to_llm(self.request) or random.choice(  # noqa: S311
            self.get_alive_agents(),
        )

    def finish(self) -> None:
        """Perform processing for game finish request.

        ゲーム終了リクエストに対する処理を行う.
        """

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
