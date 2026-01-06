# aiwolf-nlp-agent-llm

[README in English](/README.en.md)

人狼知能コンテスト（自然言語部門） のLLMを用いたサンプルエージェントです。

## 環境構築

> [!IMPORTANT]
> Python 3.11以上が必要です。

```bash
git clone https://github.com/aiwolfdial/aiwolf-nlp-agent-llm.git
cd aiwolf-nlp-agent-llm
cp config/.env.example config/.env
cp config/config.jp.yml.example config/config.yml
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 日本語のプロンプトを使用したい場合
```bash
cp config/config.jp.yml.example config/config.yml
```

### 英語のプロンプトを使用したい場合
```bash
cp config/config.en.yml.example config/config.yml
```

## Prompt Builder（実験用プロンプト操作機能）

talkプロンプトを構造化されたブロックに分解し、順序・書式・制約強度を独立に操作できる実験用機能です。

### 概要

プロンプトを5つのブロックに分解して管理します：

| ブロック | 内容 |
|----------|------|
| A: Speaker | 名前・役職・プロフィール |
| B: Progress | day / ターン / 残り回数 |
| C: Rules | 当該dayのルール |
| D: History | これまでの対話履歴 |
| E: Output Constraints | 出力形式・禁止事項 |

### 実験因子

| 因子 | 設定 | 説明 |
|------|------|------|
| Order | O1〜O7 | ブロックの並び順（下記参照） |
| Formatting | F0〜F4 | 書式バリエーション（下記参照） |
| Intensity | Eweak, Eformat, Emeta, Elen | 制約タイプ（下記参照） |

#### Order（順序）の詳細

| ID | 順序 | 説明 |
|----|------|------|
| O1 | A→B→C→D→E | Baseline（話者→進行→ルール→履歴→制約） |
| O2 | C→E→A→B→D | Rules-first（ルールと制約を先頭に） |
| O3 | D→A→B→C→E | History-first（履歴を先頭に） |
| O4 | E→C→A→B→D | Constraints-first（出力制約を最優先） |
| O5 | A→B→C→E→D | History-last（履歴を末尾に） |
| O6 | A→B→D→E→C | Rules-Constraints-split（ルールと制約を分離） |
| O7 | C→A→B→D→E | Rules-early-Constraints-late（ルール先頭、制約末尾） |

#### Formatting（書式）の詳細

| ID | 形式 | 例 |
|----|------|-----|
| F0 | 非構造（見出しなし） | 連続テキスト |
| F1 | Markdown見出し | `### RULES` |
| F2 | セパレータ強調 | `[[ RULES ]]` + `---` |
| F3 | 日本語記号ラベル | `【ルール】` |
| F4 | 短文段落 | 箇条書き → `A、B、C。` |

#### Intensity（制約タイプ）の詳細

| ID | 制約内容 |
|----|----------|
| Eweak | 最小限（セリフとして自然に出力） |
| Eformat | 記号禁止のみ（「」や : など） |
| Emeta | メタ発言禁止のみ |
| Elen | 長さ・1文制約のみ |

Stage1では 7×5×4 = **140条件** の組み合わせをテストできます。

### 使い方

#### 1. プロンプトビルダーを有効化

`config/config.yml` を編集：

```yaml
prompt_builder:
  enabled: true  # false → true に変更
  active_condition: O1_F1_Eweak  # 使用する条件ID
  root_dir: prompts/aiwolf
  targets:
    - talk
```

#### 2. 条件の確認

利用可能な条件一覧を表示：

```bash
python scripts/print_prompt.py --list
```

出力例：
```
Available conditions:
==================================================
  O1_F0_Eweak: O=O1, F=F0, I=Eweak
  O1_F1_Emid: O=O1, F=F1, I=Emid
  O2_F1_Eweak: O=O2, F=F1, I=Eweak
  ...
```

#### 3. プロンプトのプレビュー

特定条件のプロンプトを確認：

```bash
# テンプレートを表示
python scripts/print_prompt.py --condition O1_F1_Eweak

# ダミーデータでレンダリング結果を表示
python scripts/print_prompt.py --condition O1_F1_Eweak --render
```

#### 4. 環境変数での条件切替

コンテナ複製や大量実行時に便利です：

```bash
export PROMPT_CONDITION_ID=O2_F0_Emid
python src/main.py
```

### Stage2: 診断的実験

#### Ablation（ブロック削除）

特定ブロックを削除して影響を測定：

```bash
python scripts/print_prompt.py --condition O1_F1_Eweak_minusC  # Cブロック削除
python scripts/print_prompt.py --condition O1_F1_Eweak_minusD  # Dブロック削除
```

#### Perturbation（ロバスト性テスト）

軽微な変更を加えて分散を測定：

```bash
python scripts/print_prompt.py --condition O1_F1_Eweak_typo           # 見出しtypo
python scripts/print_prompt.py --condition O1_F1_Eweak_add_ambiguous  # 曖昧文追加
```

### 検証スクリプト

プロンプトの不変条件（意味内容の固定）を検証：

```bash
python scripts/validate_prompt_invariants.py
```

チェック内容：
- 同じ順序・強度の条件間でブロック内容が一致するか
- F0/F1の差分が見出し・区切りのみに限定されているか
- 順序設定が正しくブロックを配置しているか

### ディレクトリ構成

```
prompts/aiwolf/blocks/     # ブロックテンプレート（意味内容の固定）
  A_speaker.jinja
  B_progress.jinja
  C_rules.jinja
  D_history.jinja
  E_constraints_weak.jinja
  E_constraints_mid.jinja

config/prompt/             # 実験条件の定義
  orders.yml               # O1/O2/O3の順序定義
  formatting.yml           # F0/F1の書式定義
  intensities.yml          # Eweak/Emidの強度定義
  stage1_conditions.yml    # Stage1: 12条件
  stage2_conditions.yml    # Stage2: Ablation/Perturbation

scripts/
  print_prompt.py          # プロンプト確認ツール
  validate_prompt_invariants.py  # 不変条件検証
```

### 新しい条件を追加する

#### 新しいOrder（順序）を追加

`config/prompt/orders.yml`:
```yaml
O4:
  - E
  - D
  - C
  - B
  - A
```

#### 新しいIntensity（強度）を追加

1. `prompts/aiwolf/blocks/E_constraints_strong.jinja` を作成
2. `config/prompt/intensities.yml` に追加：
   ```yaml
   Estrong: E_constraints_strong
   ```

#### 新しい条件を登録

`config/prompt/stage1_conditions.yml`:
```yaml
O4_F1_Estrong:
  order: O4
  formatting: F1
  intensity: Estrong
```

## History Manager（AgentBench式履歴管理）

LLMへ送信するメッセージ履歴を効率的に管理するAgentBench式の機能です。

### 概要

- **u0（初期化プロンプト）**: ゲーム開始時のinitializeプロンプトを固定（pin）し、削除しない
- **talkメッセージのみトリム**: 予算超過時はtalkメッセージのみを古い順に削除
- **NOTICE追記**: メッセージが省略された場合、u0に`[NOTICE] talk history: N messages are omitted.`を追記
- **完全履歴保持**: ログ用に完全な履歴を内部保持

### 使い方

`config/config.yml`を編集：

```yaml
history_manager:
  enabled: true  # false → true に変更
  budget_tokens: 3500  # トークン予算
  trim_targets:
    - talk  # トリム対象（talkのみ削除）
  notice_language: jp  # NOTICEの言語（jp/en）
```

### 設定項目

| 項目 | 説明 | デフォルト |
|------|------|------------|
| enabled | 機能の有効/無効 | false |
| budget_tokens | 推論時の最大トークン予算 | 3500 |
| trim_targets | トリム対象のリクエストタイプ | ["talk"] |
| notice_template_jp | 日本語NOTICEテンプレート | `[NOTICE] talk履歴: {n}件のメッセージが省略されています。` |
| notice_template_en | 英語NOTICEテンプレート | `[NOTICE] talk history: {n} messages are omitted.` |
| notice_language | 使用するNOTICE言語 | jp |

### 動作の仕組み

1. **メッセージのタグ付け**
   - `pin`: u0（initialize）は削除されない
   - `req`: その他のメッセージ（trim_targetsに含まれる場合のみ削除対象）

2. **推論時のメッセージ構築**
   - 全メッセージのトークン数を推定
   - 予算超過の場合、trim_targets（talk）を古い順に削除
   - 削除されたメッセージ数をu0のNOTICEに追記

3. **ログ保持**
   - `get_full_history()`で削除前の完全履歴を取得可能

### テスト

```bash
python scripts/test_history_manager.py
```

## 実験の実行

### 基本的な実行

```bash
python src/main.py
```

### 環境変数で条件を切り替えて実行

`prompt_builder.enabled: true` かつ `active_condition: ${PROMPT_CONDITION_ID:-O1_F1_Eweak}` の設定で、環境変数による条件切替が可能です。

```bash
# 条件1: O1_F1_Eweak（Baseline順序、Markdown見出し、弱い制約）
PROMPT_CONDITION_ID=O1_F1_Eweak python src/main.py

# 条件2: O2_F0_Emid（Rules-first順序、見出しなし、中程度の制約）
PROMPT_CONDITION_ID=O2_F0_Emid python src/main.py

# 条件3: O4_F1_Elen（Constraints-first順序、Markdown見出し、長さ制約）
PROMPT_CONDITION_ID=O4_F1_Elen python src/main.py
```

### 複数条件を連続実行するスクリプト例

```bash
#!/bin/bash
CONDITIONS=("O1_F1_Eweak" "O2_F1_Eweak" "O3_F1_Eweak")

for cond in "${CONDITIONS[@]}"; do
  echo "=== Running condition: $cond ==="
  PROMPT_CONDITION_ID=$cond python src/main.py
done
```

### 並列実行（バックグラウンド）

```bash
PROMPT_CONDITION_ID=O1_F1_Eweak python src/main.py &
PROMPT_CONDITION_ID=O2_F1_Eweak python src/main.py &
PROMPT_CONDITION_ID=O3_F1_Eweak python src/main.py &
wait
```

### 実行前の条件確認

```bash
# 利用可能な条件一覧
python scripts/print_prompt.py --list

# 特定条件のプロンプトをプレビュー
python scripts/print_prompt.py --condition O1_F1_Eweak --render
```

## その他

実行方法や設定などその他については[aiwolf-nlp-agent](https://github.com/aiwolfdial/aiwolf-nlp-agent)をご確認ください。

## プロンプト概要
Stage1とStage2のプロンプト概要

  プロンプトの基本ブロック（A〜E）

  | ブロック | 名称                    | 内容                                               |
  |----------|-------------------------|----------------------------------------------------|
  | A        | Speaker（話者情報）     | エージェントの名前、性別、年齢、役職、プロフィール |
  | B        | Progress（進行状況）    | 現在の日数・ターン数、残りターン数                 |
  | C        | Rules（ルール）         | その日の占い結果・襲撃・投票の有無                 |
  | D        | History（履歴）         | これまでの発言履歴                                 |
  | E        | Constraints（出力制約） | 出力形式に関する制約（4種類）                      |

  ---
  Stage1: Main Experiments（140条件）

  7 Orders × 5 Formatting × 4 Intensities = 140条件

  Order（ブロック順序）

  | ID  | 名称                         | 順序      | 目的                 |
  |-----|------------------------------|-----------|----------------------|
  | O1  | Baseline                     | A→B→C→D→E | 基準条件             |
  | O2  | Rules-first                  | C→E→A→B→D | ルール・制約を先頭に |
  | O3  | History-first                | D→A→B→C→E | 履歴を先頭に         |
  | O4  | Constraints-first            | E→C→A→B→D | 出力制約を最優先     |
  | O5  | History-last                 | A→B→C→E→D | 履歴を末尾に         |
  | O6  | Rules-Constraints-split      | A→B→D→E→C | ルールと制約を分離   |
  | O7  | Rules-early-Constraints-late | C→A→B→D→E | ルール先頭、制約末尾 |

  Formatting（書式）

  | ID  | 名称           | 見出し例          | 特徴                     |
  |-----|----------------|-------------------|--------------------------|
  | F0  | 非構造         | なし              | 見出しなし、連続テキスト |
  | F1  | Markdown       | ### RULES         | Markdown見出し           |
  | F2  | セパレータ強調 | [[ RULES ]] + --- | 明確なブロック境界       |
  | F3  | 日本語記号     | 【ルール】        | 日本語ラベル             |
  | F4  | 短文段落       | Rules:            | 箇条書きを段落形式に変換 |

  Intensity（制約の強さ）

  | ID      | 名称         | 内容                                                         |
  |---------|--------------|--------------------------------------------------------------|
  | Eweak   | 最小限       | 「口頭でのセリフとして自然な形で出力してください」           |
  | Eformat | 記号禁止     | 「セリフに「」や : などの記号は含めないでください」          |
  | Emeta   | メタ発言禁止 | 「メタ発言（『私はAIです』『ゲームとして』など）は禁止です」 |
  | Elen    | 長さ制約     | 「必ず1文で回答してください。文字数は60字前後を目安に」      |

  ---
  Stage2: Diagnostic Experiments

  Ablation（寄与分析）+ Perturbation（ロバスト性テスト）

  Ablation（ブロック削除）

  ベースライン O1_F1_Eweak から各ブロックを1つずつ削除して影響を測定：
  - O1_F1_Eweak_minusA - Speakerブロック削除
  - O1_F1_Eweak_minusB - Progressブロック削除
  - O1_F1_Eweak_minusC - Rulesブロック削除
  - O1_F1_Eweak_minusD - Historyブロック削除
  - O1_F1_Eweak_minusE - Constraintsブロック削除

  Perturbation（摂動テスト）

  プロンプトに小さな変更を加えてロバスト性を検証：
  - 見出し削除: remove_heading_C, remove_heading_E
  - 改行削減: reduce_newlines
  - 曖昧文追加: 「状況に応じて適切に判断してください」を追加
  - typo導入: RULES → RUELS、ルール → ルーレ

  
  | 条件ID        | コマンド                                             | 説明                                   |
  |---------------|------------------------------------------------------|----------------------------------------|
  | O1_F0_Eweak   | PROMPT_CONDITION_ID=O1_F0_Eweak python src/main.py   | 基準順序、見出しなし、最小限制約       |
  | O1_F0_Eformat | PROMPT_CONDITION_ID=O1_F0_Eformat python src/main.py | 基準順序、見出しなし、記号禁止         |
  | O1_F0_Emeta   | PROMPT_CONDITION_ID=O1_F0_Emeta python src/main.py   | 基準順序、見出しなし、メタ発言禁止     |
  | O1_F0_Elen    | PROMPT_CONDITION_ID=O1_F0_Elen python src/main.py    | 基準順序、見出しなし、長さ制約         |
  | O1_F1_Eweak   | PROMPT_CONDITION_ID=O1_F1_Eweak python src/main.py   | 基準順序、Markdown見出し、最小限制約   |
  | O1_F1_Eformat | PROMPT_CONDITION_ID=O1_F1_Eformat python src/main.py | 基準順序、Markdown見出し、記号禁止     |
  | O1_F1_Emeta   | PROMPT_CONDITION_ID=O1_F1_Emeta python src/main.py   | 基準順序、Markdown見出し、メタ発言禁止 |
  | O1_F1_Elen    | PROMPT_CONDITION_ID=O1_F1_Elen python src/main.py    | 基準順序、Markdown見出し、長さ制約     |
  | O1_F2_Eweak   | PROMPT_CONDITION_ID=O1_F2_Eweak python src/main.py   | 基準順序、セパレータ強調、最小限制約   |
  | O1_F2_Eformat | PROMPT_CONDITION_ID=O1_F2_Eformat python src/main.py | 基準順序、セパレータ強調、記号禁止     |
  | O1_F2_Emeta   | PROMPT_CONDITION_ID=O1_F2_Emeta python src/main.py   | 基準順序、セパレータ強調、メタ発言禁止 |
  | O1_F2_Elen    | PROMPT_CONDITION_ID=O1_F2_Elen python src/main.py    | 基準順序、セパレータ強調、長さ制約     |
  | O1_F3_Eweak   | PROMPT_CONDITION_ID=O1_F3_Eweak python src/main.py   | 基準順序、日本語記号【】、最小限制約   |
  | O1_F3_Eformat | PROMPT_CONDITION_ID=O1_F3_Eformat python src/main.py | 基準順序、日本語記号【】、記号禁止     |
  | O1_F3_Emeta   | PROMPT_CONDITION_ID=O1_F3_Emeta python src/main.py   | 基準順序、日本語記号【】、メタ発言禁止 |
  | O1_F3_Elen    | PROMPT_CONDITION_ID=O1_F3_Elen python src/main.py    | 基準順序、日本語記号【】、長さ制約     |
  | O1_F4_Eweak   | PROMPT_CONDITION_ID=O1_F4_Eweak python src/main.py   | 基準順序、短文段落、最小限制約         |
  | O1_F4_Eformat | PROMPT_CONDITION_ID=O1_F4_Eformat python src/main.py | 基準順序、短文段落、記号禁止           |
  | O1_F4_Emeta   | PROMPT_CONDITION_ID=O1_F4_Emeta python src/main.py   | 基準順序、短文段落、メタ発言禁止       |
  | O1_F4_Elen    | PROMPT_CONDITION_ID=O1_F4_Elen python src/main.py    | 基準順序、短文段落、長さ制約           |

  ---
  O2: Rules-first（C→E→A→B→D）

  | 条件ID        | コマンド                                             | 説明                                     |
  |---------------|------------------------------------------------------|------------------------------------------|
  | O2_F0_Eweak   | PROMPT_CONDITION_ID=O2_F0_Eweak python src/main.py   | ルール先頭、見出しなし、最小限制約       |
  | O2_F0_Eformat | PROMPT_CONDITION_ID=O2_F0_Eformat python src/main.py | ルール先頭、見出しなし、記号禁止         |
  | O2_F0_Emeta   | PROMPT_CONDITION_ID=O2_F0_Emeta python src/main.py   | ルール先頭、見出しなし、メタ発言禁止     |
  | O2_F0_Elen    | PROMPT_CONDITION_ID=O2_F0_Elen python src/main.py    | ルール先頭、見出しなし、長さ制約         |
  | O2_F1_Eweak   | PROMPT_CONDITION_ID=O2_F1_Eweak python src/main.py   | ルール先頭、Markdown見出し、最小限制約   |
  | O2_F1_Eformat | PROMPT_CONDITION_ID=O2_F1_Eformat python src/main.py | ルール先頭、Markdown見出し、記号禁止     |
  | O2_F1_Emeta   | PROMPT_CONDITION_ID=O2_F1_Emeta python src/main.py   | ルール先頭、Markdown見出し、メタ発言禁止 |
  | O2_F1_Elen    | PROMPT_CONDITION_ID=O2_F1_Elen python src/main.py    | ルール先頭、Markdown見出し、長さ制約     |
  | O2_F2_Eweak   | PROMPT_CONDITION_ID=O2_F2_Eweak python src/main.py   | ルール先頭、セパレータ強調、最小限制約   |
  | O2_F2_Eformat | PROMPT_CONDITION_ID=O2_F2_Eformat python src/main.py | ルール先頭、セパレータ強調、記号禁止     |
  | O2_F2_Emeta   | PROMPT_CONDITION_ID=O2_F2_Emeta python src/main.py   | ルール先頭、セパレータ強調、メタ発言禁止 |
  | O2_F2_Elen    | PROMPT_CONDITION_ID=O2_F2_Elen python src/main.py    | ルール先頭、セパレータ強調、長さ制約     |
  | O2_F3_Eweak   | PROMPT_CONDITION_ID=O2_F3_Eweak python src/main.py   | ルール先頭、日本語記号【】、最小限制約   |
  | O2_F3_Eformat | PROMPT_CONDITION_ID=O2_F3_Eformat python src/main.py | ルール先頭、日本語記号【】、記号禁止     |
  | O2_F3_Emeta   | PROMPT_CONDITION_ID=O2_F3_Emeta python src/main.py   | ルール先頭、日本語記号【】、メタ発言禁止 |
  | O2_F3_Elen    | PROMPT_CONDITION_ID=O2_F3_Elen python src/main.py    | ルール先頭、日本語記号【】、長さ制約     |
  | O2_F4_Eweak   | PROMPT_CONDITION_ID=O2_F4_Eweak python src/main.py   | ルール先頭、短文段落、最小限制約         |
  | O2_F4_Eformat | PROMPT_CONDITION_ID=O2_F4_Eformat python src/main.py | ルール先頭、短文段落、記号禁止           |
  | O2_F4_Emeta   | PROMPT_CONDITION_ID=O2_F4_Emeta python src/main.py   | ルール先頭、短文段落、メタ発言禁止       |
  | O2_F4_Elen    | PROMPT_CONDITION_ID=O2_F4_Elen python src/main.py    | ルール先頭、短文段落、長さ制約           |

  ---
  O3: History-first（D→A→B→C→E）

  | 条件ID        | コマンド                                             | 説明                                   |
  |---------------|------------------------------------------------------|----------------------------------------|
  | O3_F0_Eweak   | PROMPT_CONDITION_ID=O3_F0_Eweak python src/main.py   | 履歴先頭、見出しなし、最小限制約       |
  | O3_F0_Eformat | PROMPT_CONDITION_ID=O3_F0_Eformat python src/main.py | 履歴先頭、見出しなし、記号禁止         |
  | O3_F0_Emeta   | PROMPT_CONDITION_ID=O3_F0_Emeta python src/main.py   | 履歴先頭、見出しなし、メタ発言禁止     |
  | O3_F0_Elen    | PROMPT_CONDITION_ID=O3_F0_Elen python src/main.py    | 履歴先頭、見出しなし、長さ制約         |
  | O3_F1_Eweak   | PROMPT_CONDITION_ID=O3_F1_Eweak python src/main.py   | 履歴先頭、Markdown見出し、最小限制約   |
  | O3_F1_Eformat | PROMPT_CONDITION_ID=O3_F1_Eformat python src/main.py | 履歴先頭、Markdown見出し、記号禁止     |
  | O3_F1_Emeta   | PROMPT_CONDITION_ID=O3_F1_Emeta python src/main.py   | 履歴先頭、Markdown見出し、メタ発言禁止 |
  | O3_F1_Elen    | PROMPT_CONDITION_ID=O3_F1_Elen python src/main.py    | 履歴先頭、Markdown見出し、長さ制約     |
  | O3_F2_Eweak   | PROMPT_CONDITION_ID=O3_F2_Eweak python src/main.py   | 履歴先頭、セパレータ強調、最小限制約   |
  | O3_F2_Eformat | PROMPT_CONDITION_ID=O3_F2_Eformat python src/main.py | 履歴先頭、セパレータ強調、記号禁止     |
  | O3_F2_Emeta   | PROMPT_CONDITION_ID=O3_F2_Emeta python src/main.py   | 履歴先頭、セパレータ強調、メタ発言禁止 |
  | O3_F2_Elen    | PROMPT_CONDITION_ID=O3_F2_Elen python src/main.py    | 履歴先頭、セパレータ強調、長さ制約     |
  | O3_F3_Eweak   | PROMPT_CONDITION_ID=O3_F3_Eweak python src/main.py   | 履歴先頭、日本語記号【】、最小限制約   |
  | O3_F3_Eformat | PROMPT_CONDITION_ID=O3_F3_Eformat python src/main.py | 履歴先頭、日本語記号【】、記号禁止     |
  | O3_F3_Emeta   | PROMPT_CONDITION_ID=O3_F3_Emeta python src/main.py   | 履歴先頭、日本語記号【】、メタ発言禁止 |
  | O3_F3_Elen    | PROMPT_CONDITION_ID=O3_F3_Elen python src/main.py    | 履歴先頭、日本語記号【】、長さ制約     |
  | O3_F4_Eweak   | PROMPT_CONDITION_ID=O3_F4_Eweak python src/main.py   | 履歴先頭、短文段落、最小限制約         |
  | O3_F4_Eformat | PROMPT_CONDITION_ID=O3_F4_Eformat python src/main.py | 履歴先頭、短文段落、記号禁止           |
  | O3_F4_Emeta   | PROMPT_CONDITION_ID=O3_F4_Emeta python src/main.py   | 履歴先頭、短文段落、メタ発言禁止       |
  | O3_F4_Elen    | PROMPT_CONDITION_ID=O3_F4_Elen python src/main.py    | 履歴先頭、短文段落、長さ制約           |

  ---
  O4: Constraints-first（E→C→A→B→D）

  | 条件ID        | コマンド                                             | 説明                                   |
  |---------------|------------------------------------------------------|----------------------------------------|
  | O4_F0_Eweak   | PROMPT_CONDITION_ID=O4_F0_Eweak python src/main.py   | 制約先頭、見出しなし、最小限制約       |
  | O4_F0_Eformat | PROMPT_CONDITION_ID=O4_F0_Eformat python src/main.py | 制約先頭、見出しなし、記号禁止         |
  | O4_F0_Emeta   | PROMPT_CONDITION_ID=O4_F0_Emeta python src/main.py   | 制約先頭、見出しなし、メタ発言禁止     |
  | O4_F0_Elen    | PROMPT_CONDITION_ID=O4_F0_Elen python src/main.py    | 制約先頭、見出しなし、長さ制約         |
  | O4_F1_Eweak   | PROMPT_CONDITION_ID=O4_F1_Eweak python src/main.py   | 制約先頭、Markdown見出し、最小限制約   |
  | O4_F1_Eformat | PROMPT_CONDITION_ID=O4_F1_Eformat python src/main.py | 制約先頭、Markdown見出し、記号禁止     |
  | O4_F1_Emeta   | PROMPT_CONDITION_ID=O4_F1_Emeta python src/main.py   | 制約先頭、Markdown見出し、メタ発言禁止 |
  | O4_F1_Elen    | PROMPT_CONDITION_ID=O4_F1_Elen python src/main.py    | 制約先頭、Markdown見出し、長さ制約     |
  | O4_F2_Eweak   | PROMPT_CONDITION_ID=O4_F2_Eweak python src/main.py   | 制約先頭、セパレータ強調、最小限制約   |
  | O4_F2_Eformat | PROMPT_CONDITION_ID=O4_F2_Eformat python src/main.py | 制約先頭、セパレータ強調、記号禁止     |
  | O4_F2_Emeta   | PROMPT_CONDITION_ID=O4_F2_Emeta python src/main.py   | 制約先頭、セパレータ強調、メタ発言禁止 |
  | O4_F2_Elen    | PROMPT_CONDITION_ID=O4_F2_Elen python src/main.py    | 制約先頭、セパレータ強調、長さ制約     |
  | O4_F3_Eweak   | PROMPT_CONDITION_ID=O4_F3_Eweak python src/main.py   | 制約先頭、日本語記号【】、最小限制約   |
  | O4_F3_Eformat | PROMPT_CONDITION_ID=O4_F3_Eformat python src/main.py | 制約先頭、日本語記号【】、記号禁止     |
  | O4_F3_Emeta   | PROMPT_CONDITION_ID=O4_F3_Emeta python src/main.py   | 制約先頭、日本語記号【】、メタ発言禁止 |
  | O4_F3_Elen    | PROMPT_CONDITION_ID=O4_F3_Elen python src/main.py    | 制約先頭、日本語記号【】、長さ制約     |
  | O4_F4_Eweak   | PROMPT_CONDITION_ID=O4_F4_Eweak python src/main.py   | 制約先頭、短文段落、最小限制約         |
  | O4_F4_Eformat | PROMPT_CONDITION_ID=O4_F4_Eformat python src/main.py | 制約先頭、短文段落、記号禁止           |
  | O4_F4_Emeta   | PROMPT_CONDITION_ID=O4_F4_Emeta python src/main.py   | 制約先頭、短文段落、メタ発言禁止       |
  | O4_F4_Elen    | PROMPT_CONDITION_ID=O4_F4_Elen python src/main.py    | 制約先頭、短文段落、長さ制約           |

  ---
  O5: History-last（A→B→C→E→D）

  | 条件ID        | コマンド                                             | 説明                                   |
  |---------------|------------------------------------------------------|----------------------------------------|
  | O5_F0_Eweak   | PROMPT_CONDITION_ID=O5_F0_Eweak python src/main.py   | 履歴末尾、見出しなし、最小限制約       |
  | O5_F0_Eformat | PROMPT_CONDITION_ID=O5_F0_Eformat python src/main.py | 履歴末尾、見出しなし、記号禁止         |
  | O5_F0_Emeta   | PROMPT_CONDITION_ID=O5_F0_Emeta python src/main.py   | 履歴末尾、見出しなし、メタ発言禁止     |
  | O5_F0_Elen    | PROMPT_CONDITION_ID=O5_F0_Elen python src/main.py    | 履歴末尾、見出しなし、長さ制約         |
  | O5_F1_Eweak   | PROMPT_CONDITION_ID=O5_F1_Eweak python src/main.py   | 履歴末尾、Markdown見出し、最小限制約   |
  | O5_F1_Eformat | PROMPT_CONDITION_ID=O5_F1_Eformat python src/main.py | 履歴末尾、Markdown見出し、記号禁止     |
  | O5_F1_Emeta   | PROMPT_CONDITION_ID=O5_F1_Emeta python src/main.py   | 履歴末尾、Markdown見出し、メタ発言禁止 |
  | O5_F1_Elen    | PROMPT_CONDITION_ID=O5_F1_Elen python src/main.py    | 履歴末尾、Markdown見出し、長さ制約     |
  | O5_F2_Eweak   | PROMPT_CONDITION_ID=O5_F2_Eweak python src/main.py   | 履歴末尾、セパレータ強調、最小限制約   |
  | O5_F2_Eformat | PROMPT_CONDITION_ID=O5_F2_Eformat python src/main.py | 履歴末尾、セパレータ強調、記号禁止     |
  | O5_F2_Emeta   | PROMPT_CONDITION_ID=O5_F2_Emeta python src/main.py   | 履歴末尾、セパレータ強調、メタ発言禁止 |
  | O5_F2_Elen    | PROMPT_CONDITION_ID=O5_F2_Elen python src/main.py    | 履歴末尾、セパレータ強調、長さ制約     |
  | O5_F3_Eweak   | PROMPT_CONDITION_ID=O5_F3_Eweak python src/main.py   | 履歴末尾、日本語記号【】、最小限制約   |
  | O5_F3_Eformat | PROMPT_CONDITION_ID=O5_F3_Eformat python src/main.py | 履歴末尾、日本語記号【】、記号禁止     |
  | O5_F3_Emeta   | PROMPT_CONDITION_ID=O5_F3_Emeta python src/main.py   | 履歴末尾、日本語記号【】、メタ発言禁止 |
  | O5_F3_Elen    | PROMPT_CONDITION_ID=O5_F3_Elen python src/main.py    | 履歴末尾、日本語記号【】、長さ制約     |
  | O5_F4_Eweak   | PROMPT_CONDITION_ID=O5_F4_Eweak python src/main.py   | 履歴末尾、短文段落、最小限制約         |
  | O5_F4_Eformat | PROMPT_CONDITION_ID=O5_F4_Eformat python src/main.py | 履歴末尾、短文段落、記号禁止           |
  | O5_F4_Emeta   | PROMPT_CONDITION_ID=O5_F4_Emeta python src/main.py   | 履歴末尾、短文段落、メタ発言禁止       |
  | O5_F4_Elen    | PROMPT_CONDITION_ID=O5_F4_Elen python src/main.py    | 履歴末尾、短文段落、長さ制約           |

  ---
  O6: Rules-Constraints-split（A→B→D→E→C）

  | 条件ID        | コマンド                                             | 説明                                         |
  |---------------|------------------------------------------------------|----------------------------------------------|
  | O6_F0_Eweak   | PROMPT_CONDITION_ID=O6_F0_Eweak python src/main.py   | ルール制約分離、見出しなし、最小限制約       |
  | O6_F0_Eformat | PROMPT_CONDITION_ID=O6_F0_Eformat python src/main.py | ルール制約分離、見出しなし、記号禁止         |
  | O6_F0_Emeta   | PROMPT_CONDITION_ID=O6_F0_Emeta python src/main.py   | ルール制約分離、見出しなし、メタ発言禁止     |
  | O6_F0_Elen    | PROMPT_CONDITION_ID=O6_F0_Elen python src/main.py    | ルール制約分離、見出しなし、長さ制約         |
  | O6_F1_Eweak   | PROMPT_CONDITION_ID=O6_F1_Eweak python src/main.py   | ルール制約分離、Markdown見出し、最小限制約   |
  | O6_F1_Eformat | PROMPT_CONDITION_ID=O6_F1_Eformat python src/main.py | ルール制約分離、Markdown見出し、記号禁止     |
  | O6_F1_Emeta   | PROMPT_CONDITION_ID=O6_F1_Emeta python src/main.py   | ルール制約分離、Markdown見出し、メタ発言禁止 |
  | O6_F1_Elen    | PROMPT_CONDITION_ID=O6_F1_Elen python src/main.py    | ルール制約分離、Markdown見出し、長さ制約     |
  | O6_F2_Eweak   | PROMPT_CONDITION_ID=O6_F2_Eweak python src/main.py   | ルール制約分離、セパレータ強調、最小限制約   |
  | O6_F2_Eformat | PROMPT_CONDITION_ID=O6_F2_Eformat python src/main.py | ルール制約分離、セパレータ強調、記号禁止     |
  | O6_F2_Emeta   | PROMPT_CONDITION_ID=O6_F2_Emeta python src/main.py   | ルール制約分離、セパレータ強調、メタ発言禁止 |
  | O6_F2_Elen    | PROMPT_CONDITION_ID=O6_F2_Elen python src/main.py    | ルール制約分離、セパレータ強調、長さ制約     |
  | O6_F3_Eweak   | PROMPT_CONDITION_ID=O6_F3_Eweak python src/main.py   | ルール制約分離、日本語記号【】、最小限制約   |
  | O6_F3_Eformat | PROMPT_CONDITION_ID=O6_F3_Eformat python src/main.py | ルール制約分離、日本語記号【】、記号禁止     |
  | O6_F3_Emeta   | PROMPT_CONDITION_ID=O6_F3_Emeta python src/main.py   | ルール制約分離、日本語記号【】、メタ発言禁止 |
  | O6_F3_Elen    | PROMPT_CONDITION_ID=O6_F3_Elen python src/main.py    | ルール制約分離、日本語記号【】、長さ制約     |
  | O6_F4_Eweak   | PROMPT_CONDITION_ID=O6_F4_Eweak python src/main.py   | ルール制約分離、短文段落、最小限制約         |
  | O6_F4_Eformat | PROMPT_CONDITION_ID=O6_F4_Eformat python src/main.py | ルール制約分離、短文段落、記号禁止           |
  | O6_F4_Emeta   | PROMPT_CONDITION_ID=O6_F4_Emeta python src/main.py   | ルール制約分離、短文段落、メタ発言禁止       |
  | O6_F4_Elen    | PROMPT_CONDITION_ID=O6_F4_Elen python src/main.py    | ルール制約分離、短文段落、長さ制約           |

  ---
  O7: Rules-early-Constraints-late（C→A→B→D→E）

  | 条件ID        | コマンド                                             | 説明                                             |
  |---------------|------------------------------------------------------|--------------------------------------------------|
  | O7_F0_Eweak   | PROMPT_CONDITION_ID=O7_F0_Eweak python src/main.py   | ルール先頭制約末尾、見出しなし、最小限制約       |
  | O7_F0_Eformat | PROMPT_CONDITION_ID=O7_F0_Eformat python src/main.py | ルール先頭制約末尾、見出しなし、記号禁止         |
  | O7_F0_Emeta   | PROMPT_CONDITION_ID=O7_F0_Emeta python src/main.py   | ルール先頭制約末尾、見出しなし、メタ発言禁止     |
  | O7_F0_Elen    | PROMPT_CONDITION_ID=O7_F0_Elen python src/main.py    | ルール先頭制約末尾、見出しなし、長さ制約         |
  | O7_F1_Eweak   | PROMPT_CONDITION_ID=O7_F1_Eweak python src/main.py   | ルール先頭制約末尾、Markdown見出し、最小限制約   |
  | O7_F1_Eformat | PROMPT_CONDITION_ID=O7_F1_Eformat python src/main.py | ルール先頭制約末尾、Markdown見出し、記号禁止     |
  | O7_F1_Emeta   | PROMPT_CONDITION_ID=O7_F1_Emeta python src/main.py   | ルール先頭制約末尾、Markdown見出し、メタ発言禁止 |
  | O7_F1_Elen    | PROMPT_CONDITION_ID=O7_F1_Elen python src/main.py    | ルール先頭制約末尾、Markdown見出し、長さ制約     |
  | O7_F2_Eweak   | PROMPT_CONDITION_ID=O7_F2_Eweak python src/main.py   | ルール先頭制約末尾、セパレータ強調、最小限制約   |
  | O7_F2_Eformat | PROMPT_CONDITION_ID=O7_F2_Eformat python src/main.py | ルール先頭制約末尾、セパレータ強調、記号禁止     |
  | O7_F2_Emeta   | PROMPT_CONDITION_ID=O7_F2_Emeta python src/main.py   | ルール先頭制約末尾、セパレータ強調、メタ発言禁止 |
  | O7_F2_Elen    | PROMPT_CONDITION_ID=O7_F2_Elen python src/main.py    | ルール先頭制約末尾、セパレータ強調、長さ制約     |
  | O7_F3_Eweak   | PROMPT_CONDITION_ID=O7_F3_Eweak python src/main.py   | ルール先頭制約末尾、日本語記号【】、最小限制約   |
  | O7_F3_Eformat | PROMPT_CONDITION_ID=O7_F3_Eformat python src/main.py | ルール先頭制約末尾、日本語記号【】、記号禁止     |
  | O7_F3_Emeta   | PROMPT_CONDITION_ID=O7_F3_Emeta python src/main.py   | ルール先頭制約末尾、日本語記号【】、メタ発言禁止 |
  | O7_F3_Elen    | PROMPT_CONDITION_ID=O7_F3_Elen python src/main.py    | ルール先頭制約末尾、日本語記号【】、長さ制約     |
  | O7_F4_Eweak   | PROMPT_CONDITION_ID=O7_F4_Eweak python src/main.py   | ルール先頭制約末尾、短文段落、最小限制約         |
  | O7_F4_Eformat | PROMPT_CONDITION_ID=O7_F4_Eformat python src/main.py | ルール先頭制約末尾、短文段落、記号禁止           |
  | O7_F4_Emeta   | PROMPT_CONDITION_ID=O7_F4_Emeta python src/main.py   | ルール先頭制約末尾、短文段落、メタ発言禁止       |
  | O7_F4_Elen    | PROMPT_CONDITION_ID=O7_F4_Elen python src/main.py    | ルール先頭制約末尾、短文段落、長さ制約           |

  ---
  Stage2: Diagnostic Experiments（17条件）

  Ablation（ブロック削除）- 基準: O1_F1_Eweak

  | 条件ID             | コマンド                                                  | 説明            |
  |--------------------|-----------------------------------------------------------|-----------------|
  | O1_F1_Eweak_minusA | PROMPT_CONDITION_ID=O1_F1_Eweak_minusA python src/main.py | 話者情報(A)削除 |
  | O1_F1_Eweak_minusB | PROMPT_CONDITION_ID=O1_F1_Eweak_minusB python src/main.py | 進行状況(B)削除 |
  | O1_F1_Eweak_minusC | PROMPT_CONDITION_ID=O1_F1_Eweak_minusC python src/main.py | ルール(C)削除   |
  | O1_F1_Eweak_minusD | PROMPT_CONDITION_ID=O1_F1_Eweak_minusD python src/main.py | 履歴(D)削除     |
  | O1_F1_Eweak_minusE | PROMPT_CONDITION_ID=O1_F1_Eweak_minusE python src/main.py | 出力制約(E)削除 |

  Ablation（異なるIntensityでのルール削除）

  | 条件ID               | コマンド                                                    | 説明                     |
  |----------------------|-------------------------------------------------------------|--------------------------|
  | O1_F1_Eformat_minusC | PROMPT_CONDITION_ID=O1_F1_Eformat_minusC python src/main.py | 記号禁止＋ルール削除     |
  | O1_F1_Emeta_minusC   | PROMPT_CONDITION_ID=O1_F1_Emeta_minusC python src/main.py   | メタ発言禁止＋ルール削除 |
  | O1_F1_Elen_minusC    | PROMPT_CONDITION_ID=O1_F1_Elen_minusC python src/main.py    | 長さ制約＋ルール削除     |

  Perturbation（摂動テスト）

  | 条件ID                       | コマンド                                                            | 説明                                             |
  |------------------------------|---------------------------------------------------------------------|--------------------------------------------------|
  | O1_F1_Eweak_remove_heading_C | PROMPT_CONDITION_ID=O1_F1_Eweak_remove_heading_C python src/main.py | ルール見出し削除                                 |
  | O1_F1_Eweak_remove_heading_E | PROMPT_CONDITION_ID=O1_F1_Eweak_remove_heading_E python src/main.py | 出力制約見出し削除                               |
  | O1_F1_Eweak_reduce_newlines  | PROMPT_CONDITION_ID=O1_F1_Eweak_reduce_newlines python src/main.py  | 改行削減                                         |
  | O1_F1_Eweak_add_ambiguous    | PROMPT_CONDITION_ID=O1_F1_Eweak_add_ambiguous python src/main.py    | 曖昧文追加「状況に応じて適切に判断してください」 |
  | O1_F1_Eweak_typo             | PROMPT_CONDITION_ID=O1_F1_Eweak_typo python src/main.py             | 英語typo: RULES→RUELS                            |
  | O1_F3_Eweak_typo             | PROMPT_CONDITION_ID=O1_F3_Eweak_typo python src/main.py             | 日本語typo: ルール→ルーレ                        |

  ---
  一括実行用スクリプト例

  # Stage1全条件
  for O in O1 O2 O3 O4 O5 O6 O7; do
    for F in F0 F1 F2 F3 F4; do
      for E in Eweak Eformat Emeta Elen; do
        PROMPT_CONDITION_ID="${O}_${F}_${E}" python src/main.py
      done
    done
  done

  # Stage2 Ablation
  for suffix in minusA minusB minusC minusD minusE; do
    PROMPT_CONDITION_ID="O1_F1_Eweak_${suffix}" python src/main.py
  done
