#!/usr/bin/env python3
"""
测试脚本：验证 qwen2.5-vl 训练时，如果数据中没有 <image> 标签，
ms-swift 是否会自动添加 <image> 标签
"""

import os
import sys

# 添加 swift 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from swift.llm.template.template_inputs import StdTemplateInputs
from swift.llm.template.base import Template

def test_add_default_tags():
    """测试 _add_default_tags 方法是否会自动添加 <image> 标签"""

    # 模拟用户提供的训练数据格式（没有 <image> 标签）
    test_data = {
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
    }

    # 创建 StdTemplateInputs
    inputs = StdTemplateInputs.from_dict(test_data)

    print("=" * 80)
    print("测试场景：训练数据中没有 <image> 标签")
    print("=" * 80)
    print(f"\n原始消息内容:")
    print(f"  User: {inputs.messages[0]['content']}")
    print(f"  Assistant: {inputs.messages[1]['content']}")
    print(f"\n图片数量: {len(inputs.images)}")
    print(f"图片路径: {inputs.images}")

    # 调用 _add_default_tags 方法（这是 ms-swift 在预处理时会调用的）
    print("\n" + "=" * 80)
    print("调用 _add_default_tags 方法...")
    print("=" * 80)
    Template._add_default_tags(inputs)

    # 检查结果
    print(f"\n处理后的消息内容:")
    print(f"  User: {inputs.messages[0]['content']}")
    print(f"  Assistant: {inputs.messages[1]['content']}")

    # 验证是否添加了 <image> 标签
    if '<image>' in inputs.messages[0]['content']:
        print("\n" + "=" * 80)
        print("✓ 结果：<image> 标签已自动添加！")
        print("=" * 80)
        print("\n结论：ms-swift 会自动在第一条消息前添加 <image> 标签，")
        print("      因此即使训练数据中没有 <image> 标签，VLM 也能正确接收到图片输入。")
        print("\n这不是一个 bug！ms-swift 的设计是自动处理这种情况。")
        return True
    else:
        print("\n" + "=" * 80)
        print("✗ 结果：<image> 标签未被添加！")
        print("=" * 80)
        print("\n警告：这确实是一个严重的 bug！")
        print("      训练数据中没有 <image> 标签，VLM 可能无法接收到图片输入。")
        return False

def test_with_existing_tag():
    """测试当消息中已经有 <image> 标签时的情况"""

    test_data = {
        "messages": [
            {
                "role": "user",
                "content": "<image>What is in this image?"
            },
            {
                "role": "assistant",
                "content": "This is a cat."
            }
        ],
        "images": ["/path/to/image.jpg"],
    }

    inputs = StdTemplateInputs.from_dict(test_data)

    print("\n" + "=" * 80)
    print("测试场景：训练数据中已经有 <image> 标签")
    print("=" * 80)
    print(f"\n原始消息内容:")
    print(f"  User: {inputs.messages[0]['content']}")

    Template._add_default_tags(inputs)

    print(f"\n处理后的消息内容:")
    print(f"  User: {inputs.messages[0]['content']}")

    # 验证不会重复添加标签
    tag_count = inputs.messages[0]['content'].count('<image>')
    print(f"\n<image> 标签数量: {tag_count}")

    if tag_count == 1:
        print("\n✓ 结果：标签数量正确，没有重复添加")
    else:
        print(f"\n✗ 结果：标签数量异常（期望 1，实际 {tag_count}）")

def test_multiple_images():
    """测试多张图片的情况"""

    test_data = {
        "messages": [
            {
                "role": "user",
                "content": "Compare these two images."
            },
            {
                "role": "assistant",
                "content": "They are different."
            }
        ],
        "images": ["/path/to/image1.jpg", "/path/to/image2.jpg"],
    }

    inputs = StdTemplateInputs.from_dict(test_data)

    print("\n" + "=" * 80)
    print("测试场景：训练数据中有多张图片但没有 <image> 标签")
    print("=" * 80)
    print(f"\n原始消息内容:")
    print(f"  User: {inputs.messages[0]['content']}")
    print(f"\n图片数量: {len(inputs.images)}")

    Template._add_default_tags(inputs)

    print(f"\n处理后的消息内容:")
    print(f"  User: {inputs.messages[0]['content']}")

    # 验证添加了正确数量的标签
    tag_count = inputs.messages[0]['content'].count('<image>')
    print(f"\n<image> 标签数量: {tag_count}")

    if tag_count == 2:
        print("\n✓ 结果：自动添加了 2 个 <image> 标签")
    else:
        print(f"\n✗ 结果：标签数量异常（期望 2，实际 {tag_count}）")

if __name__ == '__main__':
    print("\n" + "#" * 80)
    print("# qwen2.5-vl 训练数据 <image> 标签测试")
    print("#" * 80)

    # 运行测试
    result1 = test_add_default_tags()
    test_with_existing_tag()
    test_multiple_images()

    print("\n" + "#" * 80)
    print("# 测试完成")
    print("#" * 80)

    if result1:
        print("\n总结：用户担心的问题实际上不存在。")
        print("ms-swift 在 _preprocess_inputs 方法中会调用 _add_default_tags，")
        print("自动为没有 <image> 标签的训练数据添加标签。")
        print("\n相关代码位置：")
        print("  - swift/llm/template/base.py:914-943 (_add_default_tags 方法)")
        print("  - swift/llm/template/base.py:292 (调用 _add_default_tags)")
    else:
        print("\n总结：这确实是一个严重的 bug！需要修复。")
