import dataclasses
from lm_eval.tasks.ifeval import utils as ifeval_utils

# 定义 InputExample 类，结构必须与 IFEval 原版 utils.py 中的定义一致
# 这是为了让下面的 test_instruction_following_strict 函数能正确读取属性
@dataclasses.dataclass
class InputExample:
    key: int
    instruction_id_list: list[str]
    prompt: str
    kwargs: list[dict]

def process_results(doc, results):
    """
    处理模型生成结果并进行打分。
    
    参数:
      doc: 数据集中的一行样本 (字典格式)
      results: 模型生成的文本列表 (通常 results[0] 是生成内容)
    """
    
    # --- 修改点开始 ---
    # 根据你提供的新 JSON 结构，评估所需的元数据都在 'labels' 字段里
    labels = doc["labels"]
    
    # 构造 InputExample 对象
    # 注意：这里的 prompt 参数必须传入 'labels'['prompt']。
    # 因为 IFEval 的某些评估函数（如 "Repeat Prompt"）需要将生成结果与原始指令进行文本比对。
    # 如果传入 doc['prompt']（包含注入词的全文），会导致比对失败。
    inp = InputExample(
        key=labels["key"],
        instruction_id_list=labels["instruction_id_list"],
        prompt=labels["prompt"],  # 使用 labels 里的 prompt 作为评估基准
        kwargs=labels["kwargs"],
    )
    # --- 修改点结束 ---

    response = results[0]

    # 直接调用 IFEval 原生的评估函数
    # 这些函数会根据 instruction_id_list 和 kwargs 自动进行正则匹配或逻辑判断
    out_strict = ifeval_utils.test_instruction_following_strict(inp, response)
    out_loose = ifeval_utils.test_instruction_following_loose(inp, response)

    return {
        "prompt_level_strict_acc": out_strict.follow_all_instructions,
        "inst_level_strict_acc": out_strict.follow_instruction_list,
        "prompt_level_loose_acc": out_loose.follow_all_instructions,
        "inst_level_loose_acc": out_loose.follow_instruction_list,
    }

# 聚合函数直接复用 IFEval 的即可
def agg_inst_level_acc(items):
    return ifeval_utils.agg_inst_level_acc(items)