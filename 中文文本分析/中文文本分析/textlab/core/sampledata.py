# -*- coding: utf-8 -*-
"""生成中文新闻标题样例语料（离线、可复现）。

真实工程应使用 THUCNews 等公开语料；这里用模板拼装出 5 类各 120 条，
并刻意混入三类"噪声"，让分类难度接近真实场景：

  1. 通用句式（约 20%）：每类都会出现的套话；
  2. 跨类主体（约 10%）：如"新能源汽车"同时属于科技与财经；
  3. 标签噪声（约 5%）：故意把少量样本标错，训练时允许存在。

因此测试集准确率通常在 0.85~0.95，而非 1.00，混淆矩阵会出现非对角元素。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from . import paths

SUBJECTS = {
    "科技": ["大模型", "国产芯片", "折叠屏手机", "自动驾驶", "量子计算", "卫星互联网",
             "开源框架", "智能眼镜", "数据中心", "机器人"],
    "财经": ["A股", "人民币汇率", "房贷利率", "消费市场", "光伏产业",
             "跨境电商", "央行", "公募基金", "上市公司", "新能源汽车"],
    "体育": ["国足", "CBA", "全运会", "马拉松", "游泳队", "乒乓球队",
             "女排", "中超", "冬奥会", "电竞战队"],
    "娱乐": ["暑期档电影", "音乐节", "综艺节目", "演唱会", "电视剧",
             "电影节", "偶像团体", "纪录片", "话剧", "动漫展"],
    "社会": ["城市地铁", "社区养老", "暴雨预警", "高考", "食品安全",
             "垃圾分类", "公交线路", "医院门诊", "老旧小区", "志愿服务"],
}

ACTIONS = {
    "科技": ["发布", "实现突破", "完成融资", "开始量产", "开源", "通过测试", "宣布升级"],
    "财经": ["上涨", "回落", "创新高", "出台新政", "迎来反弹", "发布报告", "宣布降息"],
    "体育": ["夺冠", "爆冷失利", "晋级决赛", "刷新纪录", "宣布退役", "逆转取胜", "公布名单"],
    "娱乐": ["定档", "票房破亿", "官宣阵容", "口碑走高", "宣布延期", "发布预告", "拿下大奖"],
    "社会": ["正式开通", "启动试点", "发布提醒", "迎来高峰", "完成改造", "加强监管", "开放预约"],
}

TAILS = {
    "科技": ["引发行业关注", "产业链加速成熟", "多家企业跟进", "成本进一步下降", "应用场景扩大"],
    "财经": ["市场情绪回暖", "机构看法分化", "投资者保持谨慎", "政策效果待观察", "数据超出预期"],
    "体育": ["球迷热议", "教练组调整战术", "赛后发布会举行", "积分榜发生变化", "伤病情况受关注"],
    "娱乐": ["网友讨论热烈", "主创团队回应", "预售表现亮眼", "评分持续走高", "相关话题登榜"],
    "社会": ["市民反响良好", "相关部门回应", "后续将逐步推广", "运行首日平稳", "提醒注意安全"],
}

# 通用句式：哪一类都可能出现
GENERIC = {
    "subjects": ["相关部门", "多家机构", "业内专家", "某企业", "本地社区", "行业协会"],
    "actions": ["发布消息", "作出回应", "公布进展", "召开会议", "启动调研", "发布通知"],
    "tails": ["引发讨论", "受到关注", "后续将持续跟进", "具体细节尚未公布", "网友看法不一"],
}

# 跨类主体：故意让两个类别共享
AMBIGUOUS = {
    "新能源汽车": ["科技", "财经"],
    "电竞战队": ["体育", "娱乐"],
    "电影市场": ["娱乐", "财经"],
    "城市马拉松": ["体育", "社会"],
    "智能眼镜": ["科技", "娱乐"],
}

MODIFIERS = ["", "", "新一代", "国产", "多地", "今年", "首个", "开源"]


def build_corpus(per_class: int = 120, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for label in paths.CLASSES:
        for _ in range(per_class):
            r = rng.random()

            if r < 0.08:                       # 通用句式
                text = (f"{rng.choice(GENERIC['subjects'])}{rng.choice(GENERIC['actions'])}，"
                        f"{rng.choice(GENERIC['tails'])}")
                rows.append({"text": text, "label": label})
                continue

            if r < 0.16:                       # 跨类主体
                subj = rng.choice(list(AMBIGUOUS))
                act = rng.choice(ACTIONS[label])
                tail = rng.choice(TAILS[label])
                rows.append({"text": f"{subj}{act}，{tail}", "label": label})
                continue

            subj = rng.choice(SUBJECTS[label])
            act = rng.choice(ACTIONS[label])
            tail = rng.choice(TAILS[label])
            mod = rng.choice(MODIFIERS)
            text = f"{mod}{subj}{act}，{tail}"

            if r > 0.98:                       # 标签噪声：故意标错
                wrong = rng.choice([c for c in paths.CLASSES if c != label])
                rows.append({"text": text, "label": wrong})
            else:
                rows.append({"text": text, "label": label})
    rng.shuffle(rows)
    return rows


def ensure_corpus(dest: Path | None = None, per_class: int = 120,
                  seed: int = 42, force: bool = False) -> Path:
    """语料不存在（或 force=True）时生成，返回路径。"""
    dest = Path(dest) if dest else paths.CORPUS_FILE
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = build_corpus(per_class=per_class, seed=seed)
    with dest.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dest
