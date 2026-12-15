# Prompt templates

These files are the MiniMax-H3-Image prompt-enhancer templates, copied unchanged from
[SatoDive/Minimax-H3_Image_Studio-SatoDive](https://github.com/SatoDive/Minimax-H3_Image_Studio-SatoDive)
(`h3img/prompts/`, MIT License, Copyright (c) 2026 SatoDive). `swap_task.txt`, `swap_system_prompt.txt`,
`detailed_system_prompt.txt` and `t2i_detailed_task.txt` are that author's additions to the official MiniMax
templates (`t2i_task.txt`, `edit_task.txt`, `system_prompt.txt`).

## Local changes
- `subject_tags.txt` is ours: the rule that every character and object is defined once as `<Subject N>` and afterwards
  referred to only by that tag. It is inserted into `t2i_task.txt` and `t2i_detailed_task.txt` at the `{subject_rules}`
  marker (by `enhancer.task_template`). Those two files carry that marker (and, for the detailed one, a `[Subjects]`
  section and a rewritten example); the rest of them is unchanged.
- `edit_task.txt` already defines source elements as `<Subject N>` (its own convention) and `swap_task.txt` is the
  swap LoRA's short training format, so neither is changed.
