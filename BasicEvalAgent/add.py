import json

# 读取JSON文件1（原始含 steps 的列表）
with open(r'D:\SelfWorkCode\AdaP-CoIS\my_data\486_PlannerAgent_0709.json', 'r', encoding='utf-8') as f1:
    data1 = json.load(f1)

# 读取JSON文件2（BasicEvalAgent 产出的步骤列表）
with open(r'D:\SelfWorkCode\AdaP-CoIS\my_data\486_BasicEvalAgent_0709.json', 'r', encoding='utf-8') as f2:
    data2 = json.load(f2)

# 两边都是列表；将 data2 按 step_id 建立映射
stepid_to_update = {}
for upd in data2:
    sid = upd.get('step_id')
    if sid is not None:
        stepid_to_update[sid] = upd

# 遍历 data1 的每个条目，定位并合并对应 step
for item in data1 if isinstance(data1, list) else []:
    for step in item.get('steps', []):
        sid = step.get('step_id')
        if sid in stepid_to_update:
            upd = stepid_to_update[sid]
            # 更新时间戳
            if 'timestamp' in upd:
                step['timestamp'] = upd['timestamp']
            # 合并 general_ind
            upd_inds = upd.get('general_ind', []) or []
            if isinstance(upd_inds, list):
                # 先构建 name->ind 的索引
                name_to_ind = {ind.get('name'): ind for ind in step.get('general_ind', []) if isinstance(ind, dict)}
                for ind2 in upd_inds:
                    if not isinstance(ind2, dict):
                        continue
                    name = ind2.get('name')
                    if name in name_to_ind:
                        # 仅补充不存在的字段
                        src = name_to_ind[name]
                        for k, v in ind2.items():
                            if k not in src:
                                src[k] = v
                    else:
                        # 原本不存在该指标则追加
                        step.setdefault('general_ind', []).append(ind2)

# 输出合并结果
with open(r'D:\SelfWorkCode\AdaP-CoIS\my_data\486_BasicEvalAgent_0909-1.json', 'w', encoding='utf-8') as f3:
    json.dump(data1, f3, ensure_ascii=False, indent=2)

print("合并完成：已写入 1428_BasicEvalAgent_0909-1.json")