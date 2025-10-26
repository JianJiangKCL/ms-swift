# qwen2.5-vl 训练数据 <image> 标签分析报告

## 问题描述

用户担心 qwen2.5 vl 的训练数据格式如下：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "You are a surgical safety analysis expert. Is the lower gallbladder detached from the liver bed?"
    },
    {
      "role": "assistant",
      "content": "<answer>yes</answer>"
    }
  ],
  "images": ["/tos/endoscapes/train/31_54125.jpg"],
  "solution": "<answer>yes</answer>"
}
```

**担心点**：消息中没有 `<image>` 标签，VLM 可能无法接收到图片输入。

## 调查结果

### ✅ 这不是一个 bug！

ms-swift 有自动处理机制，会在预处理时自动添加 `<image>` 标签。

### 关键代码分析

#### 1. 预处理入口 (`swift/llm/template/base.py:259-292`)

```python
def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
    self._preprocess_function_call(inputs)
    if self.model_meta.is_multimodal:
        self._replace_image_tags(inputs)
        self._replace_start_image_tags(inputs)

    # ... 图片加载逻辑 ...

    if inputs.is_multimodal:
        self._add_default_tags(inputs)  # ← 关键：自动添加标签！
```

#### 2. 自动添加标签的核心逻辑 (`swift/llm/template/base.py:914-943`)

```python
@staticmethod
def _add_default_tags(inputs: StdTemplateInputs):
    """
    这个方法会自动为缺少媒体标签的数据添加标签
    """
    total_content = []
    for message in inputs.messages:
        content = message['content'] or ''
        if not isinstance(content, str):
            if message['role'] == 'user':
                return  # 放弃添加默认标签
            elif message['role'] == 'assistant':
                continue
        total_content.append(content)
    total_content = '\n'.join(total_content)
    if inputs.system:
        total_content = f'{inputs.system}\n{total_content}'

    # 对每种媒体类型（image, audio, video）
    for media_type in ['image', 'audio', 'video']:
        media_key, media_tag = f'{media_type}s', f'<{media_type}>'
        medias = getattr(inputs, media_key)
        if not isinstance(medias, list):
            medias = [medias]
        if medias:
            # 计算已有的标签数量
            num_media_tags = len(re.findall(media_tag, total_content))
            # 计算实际的媒体数量
            num_media = len(medias)
            # 计算需要添加的标签数量
            num_new_tags = num_media - num_media_tags

            # ← 关键！如果缺少标签，自动添加到第一条消息前面
            if num_new_tags > 0:
                inputs.messages[0]['content'] = media_tag * num_new_tags + inputs.messages[0]['content']
            elif num_new_tags < 0:
                logger.warning(
                    f'num_media: {num_media}, num_media_tags: {num_media_tags}, total_content: {total_content}. '
                    'We will only replace the frontmost media_tags while keeping the subsequent media_tags.')
```

### 工作流程示例

对于用户提供的数据：

**输入数据**：
```json
{
  "messages": [
    {
      "role": "user",
      "content": "Is the lower gallbladder detached from the liver bed?"
    },
    {"role": "assistant", "content": "<answer>yes</answer>"}
  ],
  "images": ["/tos/endoscapes/train/31_54125.jpg"]
}
```

**经过 `_add_default_tags` 处理后**：
```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image>Is the lower gallbladder detached from the liver bed?"
      // ← 自动添加了 <image> 标签！
    },
    {"role": "assistant", "content": "<answer>yes</answer>"}
  ],
  "images": ["/tos/endoscapes/train/31_54125.jpg"]
}
```

### 逻辑说明

1. `_add_default_tags` 会统计所有消息中 `<image>` 标签的数量
2. 对比 `images` 字段中实际图片的数量
3. 如果 `图片数量 > 标签数量`，则在第一条消息的**开头**自动添加缺失的 `<image>` 标签
4. 这样确保了即使训练数据中没有显式写 `<image>` 标签，VLM 也能正确接收图片输入

### 适用范围

这个机制对所有继承自 `Template` 的模板都有效，包括：

- ✅ `Qwen2VLTemplate` (qwen2-vl)
- ✅ `Qwen2_5VLTemplate` (qwen2.5-vl)  ← 用户关心的模型
- ✅ `Qwen3VLTemplate` (qwen3-vl)
- ✅ 其他所有 MLLM 模板（除非它们显式覆盖了 `_add_default_tags` 方法）

检查代码：`swift/llm/template/template/qwen.py:470-475`
```python
class Qwen2_5VLTemplate(Qwen2VLTemplate):
    version = 'v2_5'
    norm_bbox = 'none'
    # 没有覆盖 _add_default_tags，使用父类的默认实现
```

## 结论

### ✅ 用户的担心是不必要的

ms-swift 的设计考虑到了这种情况，会自动处理没有 `<image>` 标签的训练数据。

### 验证方式

如果用户想要验证，可以：

1. **开启调试日志**：在训练时设置 `logging_steps=1` 并查看日志
2. **检查处理后的数据**：在 `_add_default_tags` 方法后添加日志输出
3. **查看实际训练效果**：如果图片没有被正确处理，训练损失会异常或模型无法学到视觉信息

### 最佳实践建议

虽然 ms-swift 会自动添加标签，但为了代码可读性和明确性，建议：

1. **显式添加标签**：在训练数据中明确写出 `<image>` 标签
   ```json
   {
     "messages": [
       {
         "role": "user",
         "content": "<image>Is the lower gallbladder detached?"
       },
       ...
     ],
     "images": ["/path/to/image.jpg"]
   }
   ```

2. **多图场景**：如果有多张图片，明确标注位置
   ```json
   {
     "messages": [
       {
         "role": "user",
         "content": "Compare <image> and <image>"
       }
     ],
     "images": ["img1.jpg", "img2.jpg"]
   }
   ```

## 相关代码位置

- **自动添加标签逻辑**：`swift/llm/template/base.py:914-943` (`_add_default_tags` 方法)
- **调用位置**：`swift/llm/template/base.py:292` (在 `_preprocess_inputs` 中调用)
- **qwen2.5-vl 模板**：`swift/llm/template/template/qwen.py:470-475`

## 附加说明

如果用户仍然担心，可以通过以下方式进一步验证：

```python
# 在训练脚本中添加调试代码
from swift.llm.template.template_inputs import StdTemplateInputs
from swift.llm.template.base import Template

# 模拟一条训练数据
data = {
    "messages": [{"role": "user", "content": "Question without image tag"}],
    "images": ["path/to/image.jpg"]
}

inputs = StdTemplateInputs.from_dict(data)
print(f"Before: {inputs.messages[0]['content']}")

Template._add_default_tags(inputs)
print(f"After: {inputs.messages[0]['content']}")
# 输出应该是：After: <image>Question without image tag
```
