# GPT-OSS-20B Soccer Pass Prediction with Two-Stage Reasoning

Testing OpenAI's gpt-oss-20B (21B parameter open-weight LLM) for soccer pass coordinate prediction with a novel two-stage reasoning approach.

## Overview

This project explores using Large Language Models (LLMs) for spatial reasoning tasks in sports analytics. We convert tabular soccer event data into natural language prompts and leverage gpt-oss-20B's reasoning capabilities to predict pass target coordinates.

### Key Innovation: Two-Stage Reasoning

Instead of using the LLM alone, we implement a two-stage approach:

1. **Stage 1**: LLM makes initial prediction based on tactical context
2. **Stage 2**: LLM refines its prediction after seeing LightGBM's output (baseline model)

This ensemble approach achieved **40.5% improvement** over single-stage LLM predictions.

## Results

### Performance Comparison (11 validation samples)

| Model | Mean Euclidean Error | Notes |
|-------|---------------------|-------|
| LLM Stage 1 | 32.98m | Initial LLM prediction |
| LLM Stage 2 | 19.63m | **+13.36m improvement (40.5%)** |
| LightGBM | 15.45m | Baseline (33 engineered features) |

### Two-Stage Refinement Success Rate

- **Improved**: 6/11 samples (54.5%)
- **Worsened**: 1/11 samples (9.1%)
- **Best improvement**: 54.95m → 8.66m (+46.29m)

## Architecture

### Data Flow

```
Raw Event Data → Text Prompts → LLM Stage 1 → LightGBM Hint → LLM Stage 2 → Final Prediction
```

## Key Files

- `config.py` - Configuration
- `prepare_text_data.py` - Episode → text conversion
- `predict_two_stage.py` - Two-stage reasoning (main)
- `compare_with_lgb.py` - LightGBM baseline
- `analyze_reasoning.py` - Reasoning analysis

## License

MIT
