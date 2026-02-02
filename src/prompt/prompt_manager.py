"""Module that defines the PromptManager class for managing prompt conditions.

プロンプト条件を管理するPromptManagerクラスを定義するモジュール。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from prompt.prompt_builder import PromptBuilder


class PromptManager:
    """Class for managing prompt conditions and building prompts.

    プロンプト条件を管理し、プロンプトを構築するクラス。
    """

    def __init__(self, config: dict[str, Any], base_dir: Path | None = None) -> None:
        """Initialize the PromptManager.

        PromptManagerを初期化する。

        Args:
            config: Configuration dictionary containing prompt_builder settings
            base_dir: Base directory for resolving relative paths
        """
        self.config = config
        self.base_dir = base_dir or Path(__file__).parent.parent.parent

        builder_config = config.get("prompt_builder", {})
        self.enabled = builder_config.get("enabled", False)
        self.targets = builder_config.get("targets", ["talk"])

        if not self.enabled:
            return

        # Resolve active condition from config
        # Supports two formats:
        # 1. String format: "O2_F3_Eweak"
        # 2. Structured format: {order: O2, formatting: F3, intensity: weak}
        active_condition_raw = builder_config.get("active_condition", {})

        if isinstance(active_condition_raw, dict):
            # Structured format - resolve each field (supports env vars)
            self.active_condition = {
                "order": self._resolve_env_var(
                    active_condition_raw.get("order", "O1")
                ),
                "formatting": self._resolve_env_var(
                    active_condition_raw.get("formatting", "F1")
                ),
                "intensity": self._resolve_env_var(
                    active_condition_raw.get("intensity", "weak")
                ),
            }
        else:
            # String format (backward compatibility)
            active_condition = str(active_condition_raw)
            if active_condition.startswith("${") and ":-" in active_condition:
                env_var = active_condition[2:active_condition.index(":-")]
                default_value = active_condition[active_condition.index(":-") + 2:-1]
                active_condition = os.environ.get(env_var, default_value)
            self.active_condition = active_condition

        # Load configuration files
        root_dir = self.base_dir / builder_config.get("root_dir", "prompts/aiwolf")
        config_dir = self.base_dir / "config" / "prompt"

        orders_path = config_dir / "orders.yml"
        formatting_path = config_dir / "formatting.yml"
        intensities_path = config_dir / "intensities.yml"
        stage1_registry_path = config_dir / "stage1_conditions.yml"
        stage2_registry_path = config_dir / "stage2_conditions.yml"

        self.orders = self._load_yaml(orders_path)
        self.formatting = self._load_yaml(formatting_path)
        self.intensities = self._load_yaml(intensities_path)
        self.stage1_conditions = self._load_yaml(stage1_registry_path)
        self.stage2_conditions = self._load_yaml(stage2_registry_path)

        # Merge all conditions
        self.all_conditions: dict[str, dict[str, Any]] = {}
        self.all_conditions.update(self.stage1_conditions)
        self.all_conditions.update(self.stage2_conditions)

        # Initialize PromptBuilder
        blocks_dir = root_dir / "blocks"
        self.builder = PromptBuilder(
            blocks_dir=blocks_dir,
            orders=self.orders,
            formatting=self.formatting,
            intensities=self.intensities,
        )

        # Cache for built templates
        self._template_cache: dict[str, str] = {}

    def _resolve_env_var(self, value: str) -> str:
        """Resolve environment variable substitution in a string value.

        文字列値内の環境変数置換を解決する。

        Supports format: ${ENV_VAR:-default_value}

        Args:
            value: String value that may contain env var syntax

        Returns:
            Resolved string value
        """
        if not isinstance(value, str):
            return str(value)

        if value.startswith("${") and ":-" in value and value.endswith("}"):
            env_var = value[2:value.index(":-")]
            default_value = value[value.index(":-") + 2:-1]
            return os.environ.get(env_var, default_value)

        return value

    def _load_yaml(self, path: Path) -> dict[str, Any]:
        """Load a YAML configuration file.

        YAML設定ファイルを読み込む。

        Args:
            path: Path to the YAML file

        Returns:
            Parsed YAML content as dictionary
        """
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _parse_condition_id(self, condition_id: str) -> dict[str, Any] | None:
        """Parse a condition ID into its components.

        条件IDをコンポーネントにパースする。

        Parses format: O{n}_F{n}_E{intensity} (e.g., O10_F3_Eformat)
        This allows using conditions without pre-registering them in conditions.yml.

        Args:
            condition_id: Condition ID to parse (e.g., "O10_F3_Eformat")

        Returns:
            Parsed condition dict or None if format doesn't match
        """
        # Match pattern: O{number}_F{number}_E{intensity}
        pattern = r"^(O\d+)_(F\d+)_(E\w+)$"
        match = re.match(pattern, condition_id)
        if not match:
            return None

        order_id, formatting_id, intensity_id = match.groups()

        # Validate that the components exist in their respective configs
        if order_id not in self.orders:
            return None
        if formatting_id not in self.formatting:
            return None
        if intensity_id not in self.intensities:
            return None

        return {
            "order": order_id,
            "formatting": formatting_id,
            "intensity": intensity_id,
        }

    def _resolve_condition(
        self, condition: str | dict[str, Any]
    ) -> dict[str, Any]:
        """Resolve a condition configuration, handling inheritance.

        条件設定を解決し、継承を処理する。

        Args:
            condition: Condition ID string or structured condition dict

        Returns:
            Resolved condition configuration
        """
        # If condition is already a structured dict, validate and return
        if isinstance(condition, dict):
            return self._validate_structured_condition(condition)

        # String format handling
        condition_id = condition

        # First, check if condition is pre-registered
        if condition_id in self.all_conditions:
            cond = self.all_conditions[condition_id].copy()

            # Handle base inheritance (for Stage2 conditions)
            if "base" in cond:
                base_id = cond["base"]
                base_condition = self._resolve_condition(base_id)
                # Merge: base values, then override with current condition
                merged = base_condition.copy()
                for key, value in cond.items():
                    if key != "base":
                        merged[key] = value
                return merged

            return cond

        # If not pre-registered, try to parse the condition ID dynamically
        parsed = self._parse_condition_id(condition_id)
        if parsed:
            return parsed

        raise ValueError(f"Unknown condition: {condition_id}")

    def _validate_structured_condition(
        self, condition: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate a structured condition dict.

        構造化された条件dictを検証する。

        Args:
            condition: Structured condition dict with order, formatting, intensity

        Returns:
            Validated condition dict with normalized intensity key

        Raises:
            ValueError: If any component is invalid
        """
        order_id = condition.get("order", "O1")
        formatting_id = condition.get("formatting", "F1")
        intensity_id = condition.get("intensity", "weak")

        # Validate components exist
        if order_id not in self.orders:
            raise ValueError(f"Unknown order: {order_id}")
        if formatting_id not in self.formatting:
            raise ValueError(f"Unknown formatting: {formatting_id}")
        if intensity_id not in self.intensities:
            raise ValueError(f"Unknown intensity: {intensity_id}")

        return {
            "order": order_id,
            "formatting": formatting_id,
            "intensity": intensity_id,
        }

    def _get_condition_cache_key(self) -> str:
        """Generate a cache key for the current active condition.

        現在のアクティブ条件のキャッシュキーを生成する。

        Returns:
            Cache key string
        """
        if isinstance(self.active_condition, dict):
            return (
                f"{self.active_condition['order']}_"
                f"{self.active_condition['formatting']}_"
                f"{self.active_condition['intensity']}"
            )
        return str(self.active_condition)

    def get_template(self, request_type: str) -> str | None:
        """Get the prompt template for the specified request type.

        指定されたリクエストタイプのプロンプトテンプレートを取得する。

        Args:
            request_type: Request type (e.g., "talk")

        Returns:
            Prompt template string, or None if not managed by builder
        """
        if not self.enabled:
            return None

        if request_type not in self.targets:
            return None

        cache_key = f"{self._get_condition_cache_key()}_{request_type}"
        if cache_key in self._template_cache:
            return self._template_cache[cache_key]

        condition = self._resolve_condition(self.active_condition)

        template = self.builder.build(
            order_id=condition["order"],
            formatting_id=condition["formatting"],
            intensity_id=condition["intensity"],
            drop_blocks=condition.get("drop_blocks"),
            perturbation=condition.get("perturbation"),
        )

        self._template_cache[cache_key] = template
        return template

    def set_condition(self, condition: str | dict[str, Any]) -> None:
        """Set the active condition.

        アクティブな条件を設定する。

        Args:
            condition: Condition ID string or structured condition dict
        """
        # Validate the condition before setting
        self._resolve_condition(condition)

        self.active_condition = condition
        # Clear cache when condition changes
        self._template_cache.clear()

    def get_condition_info(self) -> dict[str, Any]:
        """Get information about the current active condition.

        現在のアクティブな条件に関する情報を取得する。

        Returns:
            Dictionary containing condition information
        """
        if not self.enabled:
            return {"enabled": False}

        condition = self._resolve_condition(self.active_condition)
        return {
            "enabled": True,
            "condition_id": self._get_condition_cache_key(),
            "order": condition["order"],
            "formatting": condition["formatting"],
            "intensity": condition["intensity"],
            "drop_blocks": condition.get("drop_blocks"),
            "perturbation": condition.get("perturbation"),
        }

    def list_conditions(self, stage: str | None = None) -> list[str]:
        """List all available condition IDs.

        利用可能なすべての条件IDをリストする。

        Args:
            stage: Optional filter for stage ("stage1" or "stage2")

        Returns:
            List of condition IDs
        """
        if stage == "stage1":
            return list(self.stage1_conditions.keys())
        elif stage == "stage2":
            return list(self.stage2_conditions.keys())
        else:
            return list(self.all_conditions.keys())
