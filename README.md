# aiwolf-nlp-agent-llm

人狼知能コンテスト（自然言語部門）のLLMを用いたサンプルエージェントです。

## クイックスタート

> [!IMPORTANT]
> Python 3.11以上が必要です。

```bash
git clone https://github.com/aiwolfdial/aiwolf-nlp-agent-llm.git
cd aiwolf-nlp-agent-llm

# 環境構築
cp config/.env.example config/.env
cp config/config.jp.yml.example config/config.yml
python -m venv .venv
source .venv/bin/activate
pip install -e .

# 実行
python src/main.py
```

## 設定

### LLM設定

`config/.env` でAPIキーを設定：

```bash
OPENAI_API_KEY=sk-xxx
GOOGLE_API_KEY=xxx
ANTHROPIC_API_KEY=xxx
```

`config/config.yml` で使用するLLMを選択：

```yaml
llm:
  type: openai  # openai / google / claude / ollama
```

### プロンプト設定

#### 基本設定（prompt_builder無効時）

`config/config.yml` の `prompt` セクションでJinja2テンプレートを直接記述：

```yaml
prompt:
  talk: |-
    {% include 'identity.jinja' %}
    {% include 'rules.jinja' %}
    ...
```

#### 実験用設定（prompt_builder有効時）

プロンプトの構成要素（順序・書式・制約強度）を独立に操作できます：

```yaml
prompt_builder:
  enabled: true
  active_condition:
    order: O2        # ブロックの並び順 (O1〜O10)
    formatting: F3   # 書式 (F0〜F4)
    intensity: format  # 制約強度 (weak/format/meta/len)
  targets:
    - talk
```

環境変数での上書きも可能：

```bash
export PROMPT_ORDER=O3
export PROMPT_FORMATTING=F2
export PROMPT_INTENSITY=meta
python src/main.py
```

## プロンプト構成

プロンプトは7つのブロックで構成されます：

| ID | ファイル | 内容 |
|----|----------|------|
| A | `instruction.jinja` | 行動指示 |
| B | `identity.jinja` | 話者情報（名前、役職等） |
| C | `rules.jinja` | ゲームルール |
| D | `game_state.jinja` | 進行状況（日/ターン、生存者） |
| E | `event.jinja` | イベント履歴（占い結果等） |
| F | `history.jinja` | 発言/囁き履歴 |
| G | `constraints.jinja` | 出力制約 |

### Order（順序）

| ID | 順序 | 特徴 |
|----|------|------|
| O1 | A→B→C→D→E→F→G | Baseline |
| O2 | B→C→D→E→F→G→A | 指示を末尾に（推奨） |
| O3 | C→B→D→E→F→G→A | ルールを先頭に |
| O4 | G→C→B→D→E→F→A | 制約を先頭、指示を末尾に |
| O5 | A→G→C→B→D→E→F | 履歴を末尾に |

### Formatting（書式）

| ID | 形式 | 例 |
|----|------|-----|
| F0 | 非構造 | 連続テキスト |
| F1 | Markdown | `### RULES` |
| F2 | セパレータ | `[[ RULES ]]` |
| F3 | 日本語記号 | `【ルール】` |
| F4 | 短文段落 | 箇条書き → 文形式 |

### Intensity（制約強度）

積み上げ式で適用されます：

| ID | 含まれる制約 |
|----|--------------|
| weak | セリフとして自然に出力 |
| format | weak + 記号禁止 |
| meta | format + メタ発言禁止 |
| len | meta + 長さ制約 |

### 履歴・サマリー設定

`history_config` で履歴とサマリーの動作を柔軟に制御できます。

#### 基本構成

```yaml
history_config:
  threshold: 1                    # 閾値（日数）
  before_threshold:               # 閾値以前の設定
    range: "all"                  # 範囲: "all" or 数値
    raw_history: false            # 生履歴を含めるか
    objective_summary: true       # 客観サマリーを含めるか
    subjective_summary: false     # 主観サマリーを含めるか
  after_threshold:                # 閾値以降の設定
    raw_history: true
    objective_summary: false
    subjective_summary: false
  realtime_summary: false         # 当日分を毎リクエストでサマリー化
  subjective_summary_max_chars: 300
```

#### 閾値（threshold）

| 値 | before_threshold | after_threshold |
|----|------------------|-----------------|
| 0 | なし | 当日のみ |
| 1 | 前日以前 | 当日 |
| 2 | 2日前以前 | 前日+当日 |

#### 設定パターン例

**パターンA: 前日以前は客観サマリー、当日は生履歴（デフォルト）**
```yaml
history_config:
  threshold: 1
  before_threshold:
    range: "all"
    objective_summary: true
  after_threshold:
    raw_history: true
```

**パターンB: 前日以前は主観サマリー、当日は生履歴**
```yaml
history_config:
  threshold: 1
  before_threshold:
    range: "all"
    subjective_summary: true
  after_threshold:
    raw_history: true
```

**パターンC: 前日のみサマリー（2日前以前は無視）**
```yaml
history_config:
  threshold: 1
  before_threshold:
    range: 1  # 閾値から1日分のみ
    objective_summary: true
  after_threshold:
    raw_history: true
```

**パターンD: リアルタイムモード（当日も暫定サマリー）**
```yaml
history_config:
  threshold: 1
  before_threshold:
    objective_summary: true
  after_threshold:
    raw_history: false
  realtime_summary: true
```

#### サマリーの種類

| 種類 | 説明 |
|------|------|
| 客観サマリー | 議題・結論・positive/negativeな意見を抽出 |
| 主観サマリー | エージェント視点で「怪しい人物」「信頼できる人物」などを抽出 |

客観・主観は同時に有効化可能です。

## ディレクトリ構成

```
config/
  config.yml              # メイン設定ファイル
  .env                    # APIキー
  prompt/
    orders.yml            # 順序定義
    formatting.yml        # 書式定義
    intensities.yml       # 強度定義

prompts/aiwolf/blocks/    # プロンプトテンプレート
  instruction.jinja
  identity.jinja
  rules.jinja
  game_state.jinja
  event.jinja
  history.jinja
  constraints.jinja

src/
  main.py                 # エントリーポイント
  agent/                  # エージェント実装
  prompt/                 # プロンプト管理
```

## 参考

詳細は [aiwolf-nlp-agent](https://github.com/aiwolfdial/aiwolf-nlp-agent) を参照してください。
