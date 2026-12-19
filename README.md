# Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness

[![Embo-Harness on arXiv](https://img.shields.io/badge/arXiv-2611.31201-b31b1b.svg)](https://arxiv.org/abs/2611.31201)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://dravenalg.github.io/projects/Embo-Harness/)

## 📰 News

🤖 **December 19, 2026** · GPT, Claude, Gemini, Qwen, PEAR, and Fast-RUA now support [LIBERO, LIBERO-PRO, and RoboDojo](#libero-libero-pro-and-robodojo). PEAR and Fast-RUA each completed one task successfully on all three benchmarks.

🚀 **December 2026** · Embo-Harness now supports **richer visual perception**, **multiple VLAs for action proposals**, and **more harness backends**. You can also evaluate open-source Robot-Use Agents (RUAs) like [PEAR](#pear) and [Fast-RUA](#fast-rua) on RoboLab. 📦 The `ori` branch preserves the [original paper release](https://github.com/DravenALG/Embo-Harness/tree/ori).

## Overview

**Embo-Harness** studies how frontier models can serve directly as robot policies, through two questions:

**How can we design a harness to unlock their robotic capabilities?**<br>
Align prompting, planning, action execution, and tool use with the **model's native capabilities**. Our practical recipe achieves **83.3% success on RoboLab-120** and **15/20 zero-shot real-world successes**.

<p align="center">
  <img src="assets/teaser-how.webp" alt="How: harness design progressively improves success from 43.3% to 96.7% on the 20-task exploration subset" width="600">
  <br>
  <sub>Harness design on the 20-task exploration subset.</sub>
</p>

**Why do frontier models perform so well in robotics?**<br>
Controlled experiments highlight **accurate spatial target estimation**: predicting end-effector destinations outperforms short-range action generation, while requiring explicit joint-level or frame-wise generation reduces performance.

<p align="center">
  <img src="assets/teaser-why.webp" alt="Why: explicit joint and trajectory generation reduces success, while predicting end-effector destinations improves success" width="600">
  <br>
  <sub>Spatial perception and action-generation ablations on the 20-task exploration subset.</sub>
</p>

<p align="center">
  <img src="assets/embo-harness-intro.webp" alt="Embo-Harness introduction: real-world robot manipulation and the two research questions" width="100%">
</p>

## 🛠️ Environment Setup

The default RoboLab setup uses GPT through [Codex CLI](https://developers.openai.com/codex/cli). The harness server requires Python 3.10 or newer. RoboLab runs in a separate Python 3.11 environment on Linux with an NVIDIA GPU.

### Harness server

Install Git LFS before checking out the RoboLab assets. The commands below use Conda for the server and [uv](https://docs.astral.sh/uv/) for the simulator and optional tools.

```bash
# On Ubuntu or Debian
sudo apt-get install -y ffmpeg libxt6 libglu1-mesa git-lfs
git clone https://github.com/DravenALG/Embo-Harness.git
cd Embo-Harness
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/RoboLab third_party/openpi

conda create -n embo python=3.10
conda activate embo
python -m pip install -r requirements.txt
```

For GPT, install Codex CLI with npm and use a Linux host with working sandbox support. The original release was tested with Codex CLI `0.168.0` and `0.171.0`.

```bash
npm install -g @openai/codex@0.168.0
export OPENAI_API_KEY="your_openai_api_key"
# Optional for a custom endpoint
# export OPENAI_BASE_URL="https://your-endpoint.example/v1"
```

### RoboLab simulator

Run the following commands from the repository root. Keep the `embo` environment active for the server.

```bash
# Install uv first if needed
# curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.11
(
  cd third_party/RoboLab
  git lfs install --local
  git lfs pull
  uv venv --python "$(uv python find --managed-python --resolve-links 3.11)"
  uv sync --extra isaac50
  uv pip install --python .venv/bin/python -e ../openpi/packages/openpi-client
)
```

### Optional backends and tools

Install only the components you plan to use. Run the commands in each section from the repository root.

<details>
<summary><strong>LIBERO, LIBERO-PRO, and RoboDojo simulators</strong></summary>

Run the launcher from the `embo` environment. By default it looks for `libero/bin/python` or `dojo/bin/python` under `outputs/else/embo-harness/bench_setup/`. Set `EMBO_BENCH_DATA` to a writable directory for downloaded assets (the shared-node default is `/data/NTU_slab/draven/data`). On a new machine, also set `HF_HOME` to your Hugging Face cache.

**LIBERO and LIBERO-PRO** share the pinned LIBERO-PRO checkout and a Python 3.10 MuJoCo environment. The setup script installs the simulator and verifies the PRO task definitions and initial states. Use `libero` for the base suites alone. To reuse an existing environment, set `LIBERO_PYTHON` to its interpreter.

```bash
bash scripts/prepare_benchmarks.sh libero_pro
```

**RoboDojo** requires an RTX-capable GPU with headless Vulkan and the fork's Python 3.11 / Isaac Sim 5.1 environment. The preparation script initializes the pinned XPolicyLab, IsaacLab, and cuRobo submodules and downloads about 41 GB of assets. Complete Isaac Sim's license setup before unattended runs. [RoboDojo environment dependencies](https://github.com/DravenALG/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/Dockerfile)

```bash
bash scripts/prepare_benchmarks.sh robodojo
# Point the launcher at your installed RoboDojo environment.
export ROBODOJO_PYTHON="$(conda run -n RoboDojo python -c 'import sys; print(sys.executable)')"
uv pip install --python "$ROBODOJO_PYTHON" 'websockets>=15' msgpack
```

</details>

<details>
<summary><strong>Claude Code, Gemini via Antigravity CLI, and Qwen Code</strong></summary>

These backends use MCP for robot tools and require `bubblewrap` (`bwrap`) on Linux. Select a model with `--model` for a single server or edit `model` in [robolab.yaml](config/harness/robolab.yaml) for batch runs.

| Backend | Setup | Example model |
| --- | --- | --- |
| Claude Code | Install `claude` and configure your Claude Code credentials. | `claude-fable-5-2` |
| Antigravity CLI | Install [Antigravity CLI](https://antigravity.google/product/antigravity-cli/), sign in, and check available IDs with `agy models`. | `gemini-4-neon` |
| Qwen Code | Install `qwen` (tested with `1.0.0-preview.2`). For cloud inference, export `QWENCLOUD_API_KEY` and choose `low`, `medium`, or `high` effort. | `qwen4-max` |

Each command below makes a model request using synthetic observations.

```bash
python scripts/serve_harness.py --model claude-fable-5-2 --smoke-test
python scripts/serve_harness.py --model gemini-4-neon --smoke-test
python scripts/serve_harness.py --model qwen4-max --reasoning-effort high --smoke-test
```

</details>

<details>
<summary><strong>Local vLLM for Qwen, PEAR, and Fast-RUA</strong></summary>

Install the pinned vLLM build in a separate environment. Set `VLLM_BIN` in the terminal that launches the harness.

```bash
uv venv --python 3.12 ~/.local/share/harness-vlm
uv pip install --python ~/.local/share/harness-vlm/bin/python \
  'vllm @ https://wheels.vllm.ai/3db01e548699eb6c81d808ad7f9fed6809bdb0a3/vllm-0.35.0rc1.dev431%2Bg3db01e548-cp38-abi3-manylinux_2_28_x86_64.whl'
export VLLM_BIN="$HOME/.local/share/harness-vlm/bin/vllm"
```

For local Qwen, also install Qwen Code and `bubblewrap`. Both models accept the default `xhigh` effort.

```bash
python scripts/serve_harness.py --model qwen3.8-27b --smoke-test
python scripts/serve_harness.py --model qwen4-35b-a3b --smoke-test
```

The batch launcher starts one shared vLLM service. `CUDA_VISIBLE_DEVICES` selects its GPUs, while `--gpus` selects the physical GPUs for RoboLab workers. Match `vlm.tensor_parallel_size` to your available hardware. The bundled Qwen and PEAR settings use eight GPUs, and Fast-RUA uses four.

Set `vlm.checkpoint` to override the model source. Local Qwen and PEAR can save reasoning text in the decision logs with `vlm.record_reasoning: true`. Leave this off for cloud models and Fast-RUA.

</details>

<details>
<summary><strong>VLA policies · π0.5 and Flux-Action</strong></summary>

The default GPT run leaves VLA tools disabled. To use a policy, set `vla.enabled: true` in the YAML or pass `--enable-vla`. Select `vla.policy` and set `vla.checkpoint` before launching a batch.

**π0.5** predicts 15 control frames. Install OpenPI and point `vla.checkpoint` to your local `pi05_droid_jointpos` checkpoint directory.

```bash
(
  cd third_party/openpi
  GIT_LFS_SKIP_SMUDGE=1 uv sync
  GIT_LFS_SKIP_SMUDGE=1 uv pip install --python .venv/bin/python -e .
)
```

**Flux-Action** predicts 32 control frames and requires left exterior, right exterior, and wrist RGB images. RoboLab supplies all three to the policy even when the frontier model uses fewer views.

```bash
git submodule update --init third_party/flux-action
(
  cd third_party/flux-action
  uv sync --locked --no-dev --extra encoders --extra serve
  uv pip install --python .venv/bin/python 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/
)
```

Use the [DROID checkpoint](https://huggingface.co/black-forest-labs/flux-3-action-droid) or a local model directory. For example, update the corresponding fields in the existing YAML.

```yaml
vla:
  enabled: true
  policy: flux-action
  checkpoint: black-forest-labs/flux-3-action-droid
vla_as_reference: true
```

With `vla_as_reference: false`, the model can delegate motion to the policy. With `true`, it can inspect a proposed action and execute an edited target through `refine_act`.

</details>

<details>
<summary><strong>SAM3 segmentation</strong></summary>

Install SAM3 in its own Python environment. The example uses CUDA 12.8 wheels.

```bash
git submodule update --init third_party/sam3
uv venv --python 3.12 third_party/sam3/.venv
sam_python=third_party/sam3/.venv/bin/python
uv pip install --python "$sam_python" torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$sam_python" -e third_party/sam3 'setuptools<81' \
  einops pycocotools decord scipy psutil 'websockets>=15' msgpack
```

Provide access to [facebook/sam3](https://huggingface.co/facebook/sam3) or set `sam3.checkpoint` to a local `sam3.pt` file. Enable the tool with `--enable-sam3` or `sam3.enabled: true`. Fast-RUA requires SAM3 and enables it in its own configuration.

</details>

## 🤖 Run Embo-Harness

### The Recipe

<p align="center">
  <img src="assets/harness.webp" alt="The recipe: Embo-Harness pipeline with stronger reasoning, high-resolution multi-view observations, short action sequences, and VLA refinement" width="600">
  <br>
  <sub><b>The recipe.</b> Embo-Harness pipeline and examples of how each design choice helps.</sub>
</p>

[robolab.yaml](config/harness/robolab.yaml) follows the paper's four design dimensions. The default run uses `gpt-6.2-astra` with `xhigh` reasoning effort, dual RGB views at a maximum side length of 640 pixels, and eight control frames per target.

- **Prompting** controls image resolution, camera inputs, and optional reminders.
- **Planning** sets the reasoning effort and selects implicit planning or explicit subgoals for the episode.
- **Action execution** controls how the model specifies targets, how long motions take, and whether inference overlaps motion.
- **Tool use** lets the model issue short action sequences, query a VLA policy, refine a proposal, or segment objects with SAM3.

<details>
<summary><strong>📋 Explore all supported features and configuration options</strong></summary>

The settings below refer to [robolab.yaml](config/harness/robolab.yaml) unless a row links to a dedicated configuration or script. PEAR and Fast-RUA each use their own observation and action formats.

| Category | Feature | Supported Options | Configuration |
| --- | --- | --- | --- |
| 🧠 **Backends** | GPT via Codex CLI | `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.2-astra` (default) | `model` |
| | Codex executable | Use the system CLI or a local build | `codex_source`, `codex_local_path` |
| | Claude Code | `claude-fable-5-2` | `model` |
| | Gemini via Antigravity CLI | `gemini-4-neon`, `gemini-4-neon-xhigh` | `model` |
| | Qwen Code | `qwen4-max` (cloud), `qwen3.8-27b` or `qwen4-35b-a3b` (local) | `model` |
| 🖥️ **Inference** | Shared vLLM | Share one local model across batch workers for Qwen, PEAR, or Fast-RUA | `vlm.checkpoint`, `vlm.tensor_parallel_size` |
| | GPU and context limits | Set GPU memory usage and maximum context length | `vlm.gpu_memory_utilization`, `vlm.max_model_len` |
| | Reasoning logs | Record reasoning for local Qwen or PEAR | `vlm.record_reasoning` |
| 👁️ **Perception** | RGB cameras | `single`, `dual` (default), or `triple` views at a configurable resolution | `views`, `image_size` |
| | Depth and camera poses | Include depth images, camera poses, or both | `depth`, `include_camera_pose` |
| 💬 **Prompting** | Spatial reference | Describe the robot base and gripper axes in RoboLab | `include_eef_frame` |
| | Reminders | Add guidance drawn from previous failures | `include_note`, `note_file` |
| 🗺️ **Planning** | Reasoning effort | Model-specific levels, with `xhigh` for the default GPT model | `reasoning_effort` |
| | Subgoals | Plan implicitly or specify subgoals for the episode | `plan` |
| 🦾 **Action** | End-effector targets | `eef_absolute` or `eef_delta` | `action_format` |
| | Joint targets | `joint_absolute` or `joint_delta`, with an optional prompt restriction on IK and FK | `action_format`, `disable_ik` |
| | End-effector destination | `eef_destination` uses one target per fixed chunk, with translation and rotation speed limits | `action_format` |
| | Action duration | Fixed chunks (8 frames by default) or a duration chosen by the model | `action_chunk_size`, `adaptive_action_chunk` |
| | Frame-wise control | Generate individual frames in a fixed chunk for joint or EEF targets | `direct_action_chunk` |
| | Asynchronous execution | Overlap inference with the last frames of a motion | `async_inference`, `async_tail_steps` |
| 🛠️ **Tools** | Action sequences | Send multiple targets in one call, except in `eef_destination` mode | `multiact` |
| | VLA policies | π0.5 (`pi`, 15 frames) or Flux-Action (`flux-action`, 32 frames) | `vla.enabled`, `vla.policy`, `vla.checkpoint` |
| | VLA refinement | Delegate motion to the policy or edit its proposal before calling `refine_act` | `vla_as_reference` |
| | Segmentation | Use SAM3 to locate objects in an RGB view by text description | `sam3.enabled`, `sam3.checkpoint` |
| 🤖 **RUAs** | [PEAR](#pear) | Multi-view RGB and closed-loop relative motions | [pear.yaml](config/harness/pear.yaml) |
| | [Fast-RUA](#fast-rua) | Calibrated multi-view RGB-D, Python tools, and SAM3 | [fastrua.yaml](config/harness/fastrua.yaml) |
| 🌍 **Deployment** | RoboLab | Run a single simulated task or a multi-GPU batch | [robolab.yaml](config/harness/robolab.yaml) |
| | LIBERO | Single-arm Panda on `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`. The official full set has 2,000 episodes. Select `libero_90` separately. | `--benchmark libero`, `--suite`, `--task` |
| | LIBERO-PRO | The same four base suites with `lan` (default), `object`, `swap`, and `task` perturbations. The official full set has 8,000 episodes. | `--benchmark libero_pro`, `--perturbation` |
| | RoboDojo | Two X5 arms with synchronized targets, a head camera, and two wrist cameras. The official full set has 6,300 episodes across 42 base tasks, 12 random variants, and three layout sets. | `--benchmark robodojo`, `--task`, `--seed` |
| | Physical DROID robot | Connect to `robo_interface` for operator-scored trials | [real_world.yaml](config/harness/real_world.yaml) |
| 📊 **Evaluation** | Smoke test | Request a model response with synthetic observations | [Server](scripts/serve_harness.py) · `--smoke-test` |
| | Simulator evaluation | Check four feedback-control steps, run selected trials, or preview the full official schedule | [Simulator launcher](scripts/run_harness.py) · `--sim-smoke`, `--runs`, `--set full --official --dry-run` |
| | Task sets and trials | Distribute the 20-task subset (`sub`) or all 120 tasks (`full`) across GPUs | [Batch launcher](scripts/main_harness_robolab.sh) · `--set`, `--runs`, `--gpus` |
| | Batch management | Preview assignments or resume an interrupted batch | [Batch launcher](scripts/main_harness_robolab.sh) · `--dry-run`, `--resume` |
| | Episode recovery | Retry interrupted episodes with a configurable delay | [Batch launcher](scripts/main_harness_robolab.sh) · `--episode-retries`, `--episode-retry-delay` |
| | Position estimation | Compare estimates before and after moving toward a target | [Position analysis](scripts/estimate_position.py) · `--moving` |
| | Reporting | Inspect progress, success rates, costs, and individual episodes | [Batch report](scripts/report_harness_batch.py) · [Episode statistics](scripts/read_harness_results.py) |

</details>

### Single Run

From the repository root, activate `embo`. To check the connection first, run `python scripts/serve_harness.py --smoke-test`. This calls the model with synthetic observations and exits without starting Isaac Sim.

To evaluate a task, start the policy server in one terminal.

```bash
RUN_DIR="$PWD/outputs/main_experiments/embo-harness/gpt_banana_dual_640"
python scripts/serve_harness.py --config config/harness/robolab.yaml \
  --host 127.0.0.1 --port 8000 --log-dir "$RUN_DIR/harness"
```

Run the RoboLab client in a second terminal from the same repository root. Use the same fresh run directory in both terminals.

```bash
RUN_DIR="$PWD/outputs/main_experiments/embo-harness/gpt_banana_dual_640"
third_party/RoboLab/.venv/bin/python third_party/RoboLab/policies/harness_policy/run.py \
  --task BananaInBowlTask --num-envs 1 --num-runs 3 --headless --device cuda:0 \
  --remote-host 127.0.0.1 --remote-port 8000 \
  --output-folder-name "$RUN_DIR/robolab"
```

<details>
<summary><strong>Real-world DROID deployment</strong></summary>

The [real-world configuration](config/harness/real_world.yaml) uses a separate prompt for the physical DROID robot. It requires an independently configured `robo_interface` checkout and a human operator to judge task success.

Start the server from Embo-Harness.

```bash
python scripts/serve_harness.py --config config/harness/real_world.yaml \
  --host 127.0.0.1 --port 8000
```

In a second terminal, run the client from the root of your `robo_interface` checkout.

```bash
.venv/bin/python run.py --system droid --policy harness \
  --instruction "stack blocks" --host 127.0.0.1 --port 8000 \
  --max-steps 900 --timeout 6000
```

</details>

### Batch Run

The launcher starts a server and simulator client per worker GPU. Use `--set sub` for the 20-task exploration subset or `--set full` for all 120 tasks. For a different backend, select its model in the YAML passed to `--config`.

```bash
export RUN_DIR="$PWD/outputs/main_experiments/embo-harness/gpt_dual_640_sub_3runs"
export BASE_PORT=8100
batch=(bash scripts/main_harness_robolab.sh --config config/harness/robolab.yaml
       --gpus 0,1,2,3,4,5,6,7 --set sub --runs 3)

# Preview assignments and commands without writing files
"${batch[@]}" --dry-run

# Start the batch
"${batch[@]}"
```

To continue an interrupted batch, keep the same `RUN_DIR`, model, and evaluation settings, then run `"${batch[@]}" --resume` in the same Bash session. Completed episodes are preserved.

### LIBERO, LIBERO-PRO, and RoboDojo

In a fresh `embo` shell, run the simulator launcher from the repository root. Select GPT, Claude, Gemini, or Qwen with `--model` (for cloud Qwen, use `--model qwen4-max --reasoning-effort high`). PEAR and Fast-RUA use their own model configs. These examples run the bowl-on-plate task in LIBERO and its language-perturbed PRO variant, and the object pickup task in RoboDojo.

```bash
# For Fast-RUA, change pear.yaml to fastrua.yaml and use --gpus 0,1,2,3.
run=(python scripts/run_harness.py --config config/harness/pear.yaml --gpus 0,1,2,3,4,5,6,7 --seed 0 --runs 1)
"${run[@]}" --benchmark libero --suite libero_goal --task 8
"${run[@]}" --benchmark libero_pro --suite libero_goal --task 8 --perturbation lan
"${run[@]}" --benchmark robodojo --task general_pickup

# Check real observations and motion with a four-step feedback policy.
python scripts/run_harness.py --benchmark libero --suite libero_spatial --task 0 --sim-smoke
# Preview every official RoboDojo trial.
python scripts/run_harness.py --benchmark robodojo --set full --official --dry-run
```

For LIBERO and LIBERO-PRO, `--suite` alone selects the whole suite. Task IDs and initial state indices (`--seed`) start at zero. For RoboDojo, `--seed` selects layout set 0, 1, or 2. The default is one trial per task. Use `--official` to run every initial state or layout for the selected tasks, or `--set full --official` for the complete benchmark. Leave `--seed` and `--runs` unset in official mode.

Workers share the local model across the GPUs in `--gpus`. Set `vlm.tensor_parallel_size` to match your hardware. To share a running vLLM service across launches, pass `--shared-vlm` and use distinct harness ports and Fast-RUA SAM3 ports for concurrent runs.

### The Insights

<p align="center">
  <a href="assets/spatial-estimation-table.png">
    <img src="assets/spatial-estimation-table.png" alt="Position error by reasoning effort, image resolution, and movement. Moving closer reduces median error from 7.04 to 5.48 cm. Failed grasps have a median gripper-to-target error of 8.39 cm." width="500">
  </a>
  <br>
  <sub><b>Table 6.</b> Spatial position estimation and grasp execution errors on 20 RoboLab tasks, with three trials per task.</sub>
</p>

The position estimation example uses `gpt-6-astra`. Set `OPENAI_API_KEY` and run the following command from the repository root.

```bash
third_party/RoboLab/.venv/bin/python scripts/estimate_position.py \
  --model gpt-6-astra --effort xhigh --image-size 640 --set sub --num-runs 3
```

Add `--moving` to move the gripper toward the predicted target and estimate its position again.

## 🤖 Open-Source Robot-Use Agents

PEAR and Fast-RUA use their native observation and action formats on RoboLab, LIBERO, LIBERO-PRO, and RoboDojo. Both use [local vLLM](#optional-backends-and-tools) directly and can run without Qwen Code. Each smoke test requests one model reply using synthetic observations. Use the batch commands to measure task success in simulation.

### PEAR

[PEAR](https://mit-han-lab.github.io/pear-blog/) predicts relative motions from RGB views in a closed control loop. It uses an exterior and wrist view on RoboLab and the LIBERO suites, and a head view plus both wrists on RoboDojo. [pear.yaml](config/harness/pear.yaml) selects the [Qwen3.8-27B-PEAR checkpoint](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR) and uses eight GPUs for inference by default.


Initialize PEAR and check the model response.

```bash
git submodule update --init third_party/pear
python scripts/serve_harness.py --config config/harness/pear.yaml --smoke-test
```

Run three trials per task on the 20-task subset.

```bash
RUN_DIR=outputs/main_experiments/embo-harness/pear_dual_640_sub_3runs \
  bash scripts/main_harness_robolab.sh --config config/harness/pear.yaml \
  --gpus 0,1,2,3,4,5,6,7 --set sub --runs 3
```

### Fast-RUA

[Fast-RUA](https://roboterax.github.io/Fast-RUA/) uses calibrated RGB-D observations and calls Python tools, including SAM3 segmentation. [fastrua.yaml](config/harness/fastrua.yaml) selects the [Fast-RUA-27B-RL checkpoint](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) and uses four GPUs for inference by default.

Install [SAM3](#optional-backends-and-tools) and `bubblewrap` first. Fast-RUA runs its Python tools in an isolated process using `third_party/RoboLab/.venv/bin/python`.

```bash
git submodule update --init third_party/Fast-RUA third_party/sam3
CUDA_VISIBLE_DEVICES=4,5,6,7 python scripts/serve_harness.py \
  --config config/harness/fastrua.yaml --smoke-test
```

This example reserves GPUs 4–7 for inference and runs RoboLab workers on GPUs 0 and 1.

```bash
RUN_DIR=outputs/main_experiments/embo-harness/fastrua_27b_rl_dual_640 \
  env -u __EGL_VENDOR_LIBRARY_DIRS CUDA_VISIBLE_DEVICES=4,5,6,7 \
  bash scripts/main_harness_robolab.sh --config config/harness/fastrua.yaml \
  --gpus 0,1 --set sub --runs 1
```

## 📖 Reporting

For LIBERO, LIBERO-PRO, and RoboDojo, the launcher prints the run directory under `outputs/main_experiments/embo-harness/` (or `outputs/test_experiments/embo-harness/` for `--sim-smoke`). Each run contains the trial list in `manifest.json`, individual results in `episodes/`, and worker logs in `workers/`. Scored runs report success rate and mean native score (0–1) in `summary.json`. Use `python scripts/report_harness_batch.py --run-dir PATH --watch` for progress. Repeat the original launch command with `--resume --run-dir PATH` to run only unfinished episodes.

For RoboLab, use the run directory, GPU IDs, and trial count from your batch. The first command reports progress, success rate, and mean costs across completed episodes. The second shows individual episode statistics.

```bash
RUN_DIR="$PWD/outputs/main_experiments/embo-harness/gpt_dual_640_sub_3runs"
python scripts/report_harness_batch.py --run-dir "$RUN_DIR" --gpus 0,1,2,3,4,5,6,7 --runs 3
python scripts/read_harness_results.py "$RUN_DIR"
```

## 📚 Citation

If you find our work and code useful, or build on Embo-Harness, please also cite our paper.

```bibtex
@misc{wu2026_emboharness,
  title={Embo-Harness: Towards Understanding Frontier-Model-as-Policy Harness},
  author={Xiao-Ming Wu and Kang Liao and Yuexiao Ma and Taolin Zhang and Mingqian Zhou
          and Nuo Chen and Ziming Li and Yihang Luo and Rui Li and Zhonghua Wu and Tianyu Xie
          and Xiawu Zheng and Zhongang Cai and Zhi Hou and Chen Change Loy},
  year={2026},
  eprint={2611.31201},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2611.31201},
}
```

## 🗞️ License

This project is licensed under [NTU S-Lab License 1.0](LICENSE).
