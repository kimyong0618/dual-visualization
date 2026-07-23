原项目太杂，我目前暂只能提取和修改到这个程度。

experiment_config.json能统一设置所有训练和测评代码的参数，其实我们也就关注两种路网和两个场景：
路网是PANYU_SMALL和PANYU_LARGE
场景是flat（平峰）和2peak（异常）

```json
"runs": [ //在第4行
    {"network": "PANYU_SMALL", "scenario": "flat"},
    {"network": "PANYU_SMALL", "scenario": "2peak"},
    {"network": "PANYU_LARGE", "scenario": "flat"},
    {"network": "PANYU_LARGE", "scenario": "2peak"}
  ] //自行设定，运行一种或多种都行
```

python gepCrowdNet.py训练模型，会保存模型和日志在results文件夹

**师兄群里说可以尝试把场景选择改成数据选择，这也相对方便些，我现在想的是对于一种场景，运行一次生成完所有数据，至于要不同时间的数据就只是挑选其中某些blocks的数据而已。我也并没改变原来生成的数据，都是在其基础上进行删选。原本25个blocks，现在平峰和异常的时间范围都是3h，每10min一组数据，我就把原来25blocks的数据裁为18个blocks，提取到前端展示直接换成实际的小时分钟即可，就没有单独为一个时间制作数据合集大表了**

python evaluate_rules.py生成调度效率，拥堵时间，电网局部压力数据

python eval_region_peak_debug.py生成峰值片区负荷数据以及峰值片区负荷时序数据

python eval_select_price_and_policy_peak_debug.py生成电价数据

python eval_all_road_flow_map.py生成路网数据

**以evaluate_rules.py为例，我笔记本上跑小路网一种场景大概要十几秒，跑大路网一种场景要两三分钟，几种测评单独跑的话特别对于大路网可能会有点慢，你看看能不能gpt合并优化一下**