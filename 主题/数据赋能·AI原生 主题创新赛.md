# 数据赋能·AI原生 主题创新赛

## 一、赛事背景

为促进产研队伍AI创新活力，挖掘公司潜在AI超级个体，经公司决定，面向研发中心，开启“**数据赋能·AI原生**”内部微产品创新大赛。

本次AI产品赛事不限定AI生产工具和基座模型，推荐Codex、Claude Code、CodeBuddy等。

赛道可根据个人兴趣，从以下二选一选择（也鼓励有余力的同志可以多选题一起参加，记为多次参赛）：

1）融合内部基础数据的AI原生创新产品（参考附件1相关文档）

2）面向AI的各类算法相关成果（沈老师推荐方向[附加2](https://alidocs.dingtalk.com/i/nodes/EpGBa2Lm8azvpZKjsEbkEyAOWgN7R35y?utm_scene=person_space)中查看）

参赛小组（限定2人）或个人报名（扫码附上真实身份信息加附后的微信群）后，将获得相关附件权限（赛事专用内部数据权限与说明文件，token权限在报名群内获得），结合外部可用的公开数据（如行业公开数据集、合规API接口数据等），设计并开发一款可用的AI Native产品，实现具体的实用功能。

## 二、赛事作品要求

1.  产品可运行版本（必须）：需提交可演示运行的测试版本（可以是仅本机运行版本，不需要一定部署在服务器），确保核心功能可正常使用，能够清晰展示数据接口调用、外部数据融合及AI原生特性；
    
2.  产品说明文档（必须）：2页word内，简要包含产品背景、开发工具、需求分析、功能介绍、技术架构（重点说明AI相关设计）、数据接口调用说明、外部数据来源及合规性说明、
    
3.  代码包（必须）；
    
4.  演示视频（可选）：时长5分钟内，清晰演示产品功能、操作流程、数据交互过程，突出AI原生特性及实际应用价值。
    

## 三、考评原则

沈阳教授担任考评组主考，将对提交作品主要从以下角度进行评估：

1.  基础融合性：有效结合应用了内部网关接口相关数据能力，但不可在产品形态中展示过多明细原始数据。（选择赛道2的可以不用考虑这点）
    
2.  创新原生性：产品需遵循AI Native核心特征，从设计、架构、开发、数据流转到交互流程，以AI能力为核心底座，而非仅仅在传统工具上简单叠加AI功能。
    
3.  市场价值性：产品具备一定的市场价值。
    
4.  在产品中体现的某些技术事实领先的模块将酌情加分。
    

## 四、赛程安排：

### ①报名入群与开发阶段：

即日起至**5月10日**，比赛提供了专属的微信交流群。如二维码过期，可钉钉联系 $\color{#0089FF}{@朱旭琪(朱旭琪（小龙虾）)}$  

![7d6bb131a4323e806d2437913fa04134.jpeg](https://alidocs.oss-cn-zhangjiakou.aliyuncs.com/res/mxPOG5zKeYA9knKa/img/2e96fe06-4878-4aaa-a212-a197d7e5e96c.jpeg)

沈阳老师将在五一假期期间，在群内与参赛者进行AI编程和产品创意方面的交流与沟通，以及相关分享。

### ②答辩时间

将在5月10日之后，安排合适的时间（暂定5月11日、5月12日晚上），组织作品演示答辩。答辩流程另行发布。

## 五、赛事奖励

| 奖项等级 | 数量 | 奖励内容 |
| --- | --- | --- |
| 一等奖 | 1名 | 荣誉证书+现金奖励3000元 |
| 二等奖 | 2名 | 荣誉证书+现金奖励2000元 |
| 三等奖 | 3名 | 荣誉证书+现金奖励1000元 |

参赛产品后续如有落地，前三个月产生的产品直接营收，将40%激励原始创作者。

### 附件一：赛道1的相关文档：

[请至钉钉文档查看附件《赛事标准字段》。](https://alidocs.dingtalk.com/i/nodes/6LeBq413JAzGK9XesrlmndDv8DOnGvpb?cid=61537784311&corpId=dingf98e4b8492d56a67&doc_type=wiki_doc&iframeQuery=anchorId%3DX02moibg56jc9jgnjxyblb&utm_medium=im_card&utm_scene=person_space&utm_source=im)

[请至钉钉文档查看附件《样例数据.txt》。](https://alidocs.dingtalk.com/i/nodes/6LeBq413JAzGK9XesrlmndDv8DOnGvpb?cid=61537784311&corpId=dingf98e4b8492d56a67&doc_type=wiki_doc&iframeQuery=anchorId%3DX02moibsh5xyb2g3o5yw9r&utm_medium=im_card&utm_scene=person_space&utm_source=im)

```plaintext
import json
import requests

ES_TOKEN = 'xxx'
params = {}
# 索引名称，支持多个使用英文,连接
params["index"] = 'wx'
# 具体的查询语句
params["statement"] = '{"size": 5,"query": {"bool": {"must": [{"term": {"platform_name": {"value": "微信"}}}]}}}'
# 开始时间（毫秒数），网关会使用此参数动态拼接索引开始日期，最好和文章的发布时间保持一致
params["startStamp"] = 1777169182000
# 结束时间（毫秒数），网关会使用此参数动态拼接索引结束日期，最好和文章的发布时间保持一致
params["endStamp"] = 1777255582000
headers = {
	# token，比赛专属，报名群内可获得
	"Authorization": ES_TOKEN,
	"Content-Type": "application/json"
}
try:
	response = requests.post("http://gateway.gsdatas.cn:82/es/search/sharding/three", headers=headers, json=params)
	response.raise_for_status()  # 检查请求是否成功
	result = response.text
	if result:
		res_data = json.loads(result)
		if 'code' in res_data:
			# 需要针对具体的错误单独处理，参考链接：http://wiki.gstai.com/web/#/24?page_id=3713
			pass
		else:
			print(f"网关调用成功:{res_data}")
except Exception as e:
	print(f"查询ES网关出现异常:{e}")
```

### 附件二：赛道2的相关文档
 