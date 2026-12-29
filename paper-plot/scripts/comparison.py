"""Mappings for the version 4 comparison and radar templates."""
from __future__ import annotations

import numpy as np
from sources import require

REPS = set("A04 A06 A09 A10 A11 A19 C13 J11 J27".split())
CONDITIONS = {"A02","A16"}
TWO = {"A07","A13","A15"}
COMPONENTS = {"A03","A12","A17"}
SCORES = set("A20 D12 D13 D27 D28 D29 D30 D31 D32".split())
RADARS = set("D12 D27 D28 D29 D31".split())
TARGETS={"A09","A11"}
EXTRA=REPS | CONDITIONS | TWO | COMPONENTS | SCORES | set("A08 A14 A21 A22 A23 A24 A25 D14 E03 E24 F15 J13 J14 E04 E13 J16 J28".split())
REQUIRED_UNITS=REPS|CONDITIONS|TWO|COMPONENTS|{"A08","A14","A21","A23","A24","A25","J28","D14","E24"}
OPTIONS_FOR={
    "groups":TWO|CONDITIONS|COMPONENTS|{"D29","A21","A22","A23","A25","E03","J28"},
    "names":(SCORES-{"D28","D29"})|{"J13","J14","F15"},
    "reference":TARGETS,
}
def role(idx):
    if idx in REPS:
        return "每列是一种方法，每行为一次独立重复测量。需注明测量量与单位。" + (
            "必须用 options.reference 指定实际目标值，按数值越高越好计算。" if idx in TARGETS else
            "第一列为对照，独立组按 Welch 区间估计差异。" if idx=="C13" else
            "各组均值使用 95% t 区间。" if idx=="A10" else "")
    if idx in CONDITIONS:
        return "第一列为工况编号，其余每列一种方法。每个工况至少两次观测，按编号升序填写 options.groups 或直接用编号。注明横轴工况及测量单位。"
    if idx in TWO:
        return "两行依次为两个条件，每列为一种方法。用 options.groups 依次填写两个条件名，差值用第二行减第一行。"
    if idx in COMPONENTS:
        return "每列一种方案，每行一个非负分量。用 options.groups 依次填写各分量名称。各分量单位必须一致。"
    if idx in SCORES:
        base="各列为已经同向化的 0–1 评分，越高越好。需说明评分依据和行列顺序。不会自动归一化或倒转指标。"
        return base+{
            "D28":"每行是同一方法的一次重复试验，至少四行。带状区域为四分位距。",
            "D29":"按顺序放两行，指定 options.groups 两个条件名称。",
            "D27":"首行为共同基线，后续 2–4 个候选方案。options.names 按行填写全部方法名。",
            "D31":"首行为逐项目标，接着两行为候选方案。options.names 按行填写三项名称。",
        }.get(idx,"每行一个方法。options.names 按行填写全部方法名。")
    return {
        "A08":"一行，首个数值为起点，后续各列为有符号增量。请注明用量和单位。",
        "A14":"一行，每列为一类非负整数频数，至少一项为正。",
        "A21":"各行按阶段顺序排列，各列为方法，数值越大排名越靠前。用 options.groups 注明阶段名。并列名次需另定规则。",
        "A22":"五行依次为非常反对、反对、中性、赞同、非常赞同。各列是各项目的非负整数计数。",
        "A23":"依次为组号、前测、后测三列。每行对应同一对象。各组至少两个独立对象，差值按后测减前测。",
        "A24":"每行一个共同任务，各列不同方法的同向分数。高分胜出，平分计半胜。",
        "A25":"每行一个任务，第一列为基准，后续为其他方法。用 options.groups 按行注记任务名称。",
        "D14":"两列是相同量纲、同一对象的两次测量。第二列减第一列，一致性界限取均值 ± 1.96 倍样本标准差。",
        "E04":"选轮次、训练损失、验证损失、训练准确率和验证准确率五列，轮次递增，准确率用 0–1 表示。提供轮次轴名 xlabel。",
        "E13":"只选真值 0/1 和一个模型的正类概率两列。按 0.01 到 0.99 的 121 点扫描 F1，勿在测试集调参。",
        "J16":"三列依次是非负随访时间、0/1 事件标记、数值组号。事件为 1，右删失为 0。注明时间单位 xlabel。组名显示为 G 加组号。",
        "J28":"三列依次为组号、前测、后测。按组显示后减前的差值和 95% t 区间。ylabel 填写差值名称及单位，options.groups 指定按组号升序的标签。",
        "E03":"首列为 0/1 真值，其余列为阳性概率。须提供实际分类阈值 options.threshold 和 options.groups 阴性、阳性名称。",
        "E24":"首列为测试折编号，其余每列为一种模型在对应折的评分。首个模型为参考，只展示描述性差异。",
        "F15":"每行一个影响因素，依次为低值和高值下的相对变化百分数。用 options.names 指定因素名称。",
        "J13":"每行一个独立估计，两列依次为效应量和正标准误。用 options.names 填写研究名，须符合共同效应假设。",
        "J14":"每行一组，两列依次为成功次数和总次数，options.names 指定组名。二项比例使用 95% Wilson 区间。",
    }[idx]

def validate(idx, data, options, warnings, check_names, finite, *, structure_only=False):
    n,m=data.shape
    def val(title, count):
        if structure_only and title not in options:
            warnings.append(f"出图时须提供 options.{title}，按原表顺序填写 {count} 个名称")
            return
        check_names(options.get(title),count,'options.'+title)
    if idx in REPS:
        require(n>=2 and 2<=m<=12,"请提供 2–12 组、每组至少两次独立观测")
        if idx in TARGETS:
            if not structure_only or "reference" in options:
                require(finite(options.get("reference")),"必须提供同单位的实际目标 options.reference")
            else:
                warnings.append("必须提供同单位的实际目标 options.reference")
            warnings.append("正值为高于目标，达标按大于等于计算。低值更优的指标请另行确认方向")
        if idx in {"A09","A10","J27"}:
            warnings.append("均值 95% t 区间以独立重复为前提，没有进行多重比较校正")
        if idx=="C13":
            require((np.ptp(data,axis=0)>0).all(),"Welch 比较需要组内变异")
            warnings.append("各独立组分别相对第一列计算 Welch 区间，未作多重比较校正")
    elif idx in CONDITIONS|{"A23","J28"}:
        groups,counts=np.unique(data[:,0],return_counts=True)
        if idx in {"A23","J28"}:
            require(m==3 and 1<=len(groups)<=12,"需组号、前测、后测三列，支持 1–12 个组")
            warnings.append("各行按同一对象配对，确认组内对象相互独立，差值为第三列减第二列")
        else:
            require(2<=len(groups)<=6 and 3<=m<=7,"分组模板需要 2–6 个工况及 2–6 种方法")
            if idx=="A16":warnings.append("误差棒为每个工况下各方法的均值 ± 1 个标准误")
        require(counts.min()>=2,"每个工况或配对组至少两次有效观测")
        if "groups" in options:val("groups",len(groups))
        warnings.append("工况或组标签按编号升序排列 "+str(groups.tolist()))
    elif idx in TWO:
        require(n==2 and 2<=m<=10,"两行对应两个条件，方法数为 2–10")
        val("groups",2)
        if idx=="A13":require(data.min()>=0,"镜像长度要求非负")
        warnings.append("第二行减第一行，百分数相减用百分点。逐列核对同一方法")
    elif idx in COMPONENTS:
        require(2<=n<=5 and 2<=m<=10 and data.min()>=0 and data.sum(0).min()>0,"需 2–5 行非负分量、2–10 列方案，每列总量应为正")
        val("groups",n)
    elif idx in SCORES:
        require(3<=m<=10 and data.min()>=0 and data.max()<=1,"请选择 3–10 个已同向化的 0–1 评分指标，不要混用原值和百分数")
        if idx=="D28":
            require(n>=4,"四分位带至少需要四次重复测量")
        elif idx=="D29":
            require(n==2,"D29 对比两个条件，输入必须为两行")
            val("groups",2)
        else:
            low,high={"D12":(2,4),"D27":(3,5),"D31":(3,3),"D30":(2,4),"A20":(2,12)}.get(idx,(2,6))
            require(low<=n<=high,f"{idx} 需要 {low}–{high} 行。更多方法可分面或用矩阵")
            val("names",n)
        warnings.append("已核对 0–1 范围。各列须按同方向、同基准评分，越大越好。来源和归一化方法需由项目记录确认")
        if idx in {"D27","D31"}:warnings.append("首行用作共同基线或目标")
    elif idx in {"A08","A14"}:
        require(n==1 and 2<=m<=12,"输入仅一行，各阶段或类别分别占一列")
        if idx=="A14":require(data.min()>=0 and data.sum()>0 and np.all(data==np.floor(data)),"频数必须是非负整数，且合计为正")
    elif idx in {"A21","A25","A24"}:
        require(2<=m<=10 and n>=2,"至少两个共同任务，2–10 种方法")
        if idx!="A24":
            require(n<=12,"为便于逐项标名，每张至多 12 个任务或阶段")
            val("groups",n)
        if idx=="A21":
            require(all(len(np.unique(v))==m for v in data),"存在并列，请明确名次规则后定制")
        if idx=="A25":warnings.append("首列为基准，按每项分数减基准分数得到差值")
        else:warnings.append("同一行是同一任务，越大越好"+("，同分各计半胜" if idx=="A24" else ""))
    elif idx=="A22":
        require(n==5 and 2<=m<=12 and data.min()>=0 and (data.sum(0)>0).all() and np.all(data==np.floor(data)),"量表需要五行非负整数计数，各项目合计为正")
        if "groups" in options:val("groups",5)
        warnings.append("中立计数居中，最后两行计入赞同比例，请核对量表顺序")
    elif idx=="D14":
        require(n>=3 and m==2 and np.ptp(data[:,1]-data[:,0])>0,"一致性分析需要至少三对测量且有差值变异")
        warnings.append("差值须有可解释的同一单位，界限按均值 ± 1.96 SD。需核对差值分布与异方差")
    elif idx=="E04":
        require(m==5 and n>=2 and (np.diff(data[:,0])>0).all() and data[:,3:].min()>=0 and data[:,3:].max()<=1,"轮次、训练损失、验证损失、训练准确率和验证准确率共五列。轮次须递增，准确率须在 0–1")
        warnings.append("按首次取得最小验证损失的轮次读取验证准确率，请确认训练和验证用的样本集")
    elif idx=="E13":
        require(m==2 and set(data[:,0])=={0.,1.} and data[:,1].min()>=0 and data[:,1].max()<=1 and len(np.unique(data[:,1]))>2,"仅选 0/1 真值和一个模型的连续正类概率")
        warnings.append("用 121 个候选阈值比较。验证集上 F1 最大处若并列则取最小阈值。不要用测试集选择阈值")
    elif idx=="J16":
        require(m==3 and n>=2 and data[:,0].min()>=0 and data[:,0].max()>0 and set(data[:,1])<={0.,1.} and data[:,1].sum()>0 and np.all(data[:,2]==np.floor(data[:,2])) and len(np.unique(data[:,2]))<=4,"随访时间非负，事件为 1、右删失为 0，至少有一个事件。使用 1–4 个整数组号")
        warnings.append("在险人数按时点前统计，同刻事件计数除以对应在险人数。核实独立删失假设和时间起点")
    elif idx=="E03":
        require(2<=m<=5 and set(data[:,0])=={0.,1.} and data.min()>=0 and data.max()<=1,"首列必须同时含 0/1 真值，后接 1–4 列 0–1 预测概率")
        if not structure_only or "threshold" in options:
            require(finite(options.get("threshold")) and 0<=options["threshold"]<=1,"请用 options.threshold 明确实际分类阈值")
        else:
            warnings.append("请用 options.threshold 明确实际分类阈值")
        val("groups",2)
        warnings.append("预测概率大于或等于阈值时判为阳性，百分比按真值行归一化")
    elif idx=="E24":
        require(2<=n<=12 and 3<=m<=7 and len(np.unique(data[:,0]))==n,"首列为不重复的测试折编号，2–12 折，2–6 个模型")
        warnings.append("差值相对首个模型。各折通常相关，只作描述")
    elif idx in {"F15","J13","J14"}:
        require(2<=n<=12 and m==2,"需两列，2–12 行")
        val("names",n)
        if idx=="J13":
            require(data[:,1].min()>0,"每项标准误必须为正")
            warnings.append("共同效应假设下按逆方差加权。核对研究独立性、效应量定义和异质性")
        if idx=="J14":
            require(data.min()>=0 and (data[:,1]>0).all() and (data[:,0]<=data[:,1]).all() and np.all(data==np.floor(data)),"需非负整数计数，成功次数不可超过正的试验总次数")
    else:raise ValueError("Missing data contract "+idx)
