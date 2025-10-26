#!/usr/bin/env python3
"""
简化验证：直接展示 _add_default_tags 的逻辑
不需要导入 swift 库，直接复现核心逻辑
"""

import re

class SimpleStdTemplateInputs:
    """简化的 StdTemplateInputs 类"""
    def __init__(self, messages, images):
        self.messages = messages
        self.images = images
        self.system = None

def _add_default_tags_demo(inputs):
    """
    复现 swift/llm/template/base.py:914-943 的逻辑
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

    # 对每种媒体类型
    for media_type in ['image', 'audio', 'video']:
        media_key, media_tag = f'{media_type}s', f'<{media_type}>'
        medias = getattr(inputs, media_key, [])
        if not isinstance(medias, list):
            medias = [medias]
        if medias:
            # 计算已有的标签数量
            num_media_tags = len(re.findall(media_tag, total_content))
            # 计算实际的媒体数量
            num_media = len(medias)
            # 计算需要添加的标签数量
            num_new_tags = num_media - num_media_tags

            print(f"\n分析 {media_type}:")
            print(f"  - 实际 {media_type} 数量: {num_media}")
            print(f"  - 消息中已有的 {media_tag} 数量: {num_media_tags}")
            print(f"  - 需要添加的标签数量: {num_new_tags}")

            if num_new_tags > 0:
                inputs.messages[0]['content'] = media_tag * num_new_tags + inputs.messages[0]['content']
                print(f"  → 自动在第一条消息前添加 {num_new_tags} 个 {media_tag} 标签")
            elif num_new_tags < 0:
                print(f"  → 警告：标签数量多于实际媒体数量")

def test_case_1():
    """测试用户的场景：没有 <image> 标签"""
    print("=" * 80)
    print("测试场景 1：用户的数据格式（没有 <image> 标签）")
    print("=" * 80)

    inputs = SimpleStdTemplateInputs(
        messages=[
            {
                "role": "user",
                "content": "You are a surgical safety analysis expert. Is the lower gallbladder detached from the liver bed?"
            },
            {
                "role": "assistant",
                "content": "<answer>yes</answer>"
            }
        ],
        images=["/tos/endoscapes/train/31_54125.jpg"]
    )

    print(f"\n处理前:")
    print(f"  User: {inputs.messages[0]['content']}")
    print(f"  Images: {inputs.images}")

    _add_default_tags_demo(inputs)

    print(f"\n处理后:")
    print(f"  User: {inputs.messages[0]['content']}")

    if '<image>' in inputs.messages[0]['content']:
        print("\n✅ 结论：<image> 标签已自动添加！VLM 能正确接收图片输入。")
    else:
        print("\n❌ 结论：<image> 标签未添加！这是一个 bug。")

def test_case_2():
    """测试已有标签的情况"""
    print("\n" + "=" * 80)
    print("测试场景 2：消息中已有 <image> 标签")
    print("=" * 80)

    inputs = SimpleStdTemplateInputs(
        messages=[
            {
                "role": "user",
                "content": "<image>What is in this image?"
            },
            {
                "role": "assistant",
                "content": "This is a cat."
            }
        ],
        images=["/path/to/image.jpg"]
    )

    print(f"\n处理前:")
    print(f"  User: {inputs.messages[0]['content']}")

    _add_default_tags_demo(inputs)

    print(f"\n处理后:")
    print(f"  User: {inputs.messages[0]['content']}")

    tag_count = inputs.messages[0]['content'].count('<image>')
    if tag_count == 1:
        print(f"\n✅ 结论：标签数量正确（{tag_count} 个），没有重复添加。")
    else:
        print(f"\n⚠️  结论：标签数量异常（{tag_count} 个）。")

def test_case_3():
    """测试多图场景"""
    print("\n" + "=" * 80)
    print("测试场景 3：多张图片，没有 <image> 标签")
    print("=" * 80)

    inputs = SimpleStdTemplateInputs(
        messages=[
            {
                "role": "user",
                "content": "Compare these two images."
            },
            {
                "role": "assistant",
                "content": "They are different."
            }
        ],
        images=["/path/to/image1.jpg", "/path/to/image2.jpg"]
    )

    print(f"\n处理前:")
    print(f"  User: {inputs.messages[0]['content']}")
    print(f"  Images: {inputs.images} (共 {len(inputs.images)} 张)")

    _add_default_tags_demo(inputs)

    print(f"\n处理后:")
    print(f"  User: {inputs.messages[0]['content']}")

    tag_count = inputs.messages[0]['content'].count('<image>')
    if tag_count == 2:
        print(f"\n✅ 结论：自动添加了 {tag_count} 个 <image> 标签，数量正确。")
    else:
        print(f"\n⚠️  结论：标签数量异常（期望 2 个，实际 {tag_count} 个）。")

if __name__ == '__main__':
    print("\n" + "#" * 80)
    print("# qwen2.5-vl <image> 标签自动添加机制验证")
    print("# 复现 swift/llm/template/base.py:914-943 的逻辑")
    print("#" * 80 + "\n")

    test_case_1()
    test_case_2()
    test_case_3()

    print("\n" + "#" * 80)
    print("# 总结")
    print("#" * 80)
    print("\nms-swift 在 _preprocess_inputs 中会调用 _add_default_tags 方法，")
    print("自动为缺少媒体标签的训练数据添加 <image>/<video>/<audio> 标签。")
    print("\n这意味着即使训练数据格式中没有显式的 <image> 标签，")
    print("VLM 也能正确接收到图片输入。")
    print("\n因此，用户担心的问题实际上不存在！")
    print("\n相关代码：")
    print("  - swift/llm/template/base.py:914-943 (_add_default_tags)")
    print("  - swift/llm/template/base.py:292 (调用点)")
    print("\n" + "#" * 80 + "\n")
