from time import sleep
import matplotlib.pyplot as plt
from shapely.geometry import LineString
import contextily as ctx
import geopandas as gpd
import math
from geopy.distance import geodesic
import json
from datetime import datetime
import copy


def Draw(points: dict, plotName: bool, polylines: list, rectList: list, cycList: list, radius: float):
    # 在高德地图绘制点，线，矩形，园
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = ["SimHei"]
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    fig, ax = plt.subplots(figsize=(8, 8))

    for key, val in points.items():
        loc = list(map(float, val.split(",")))[::-1]
        ax.scatter(loc[1], loc[0], c="red", label="Red Points")
        if plotName:
            ax.text(loc[1], loc[0], key)

    drawData = {"geometry": []}
    for line in polylines:
        if type(line) == str:
            line = [(float(val[0]), float(val[1])) for val in [point.split(",") for point in line.split(";")]]
        drawData["geometry"].append(LineString(line))

    for rect in rectList:
        x0, y0, x1, y1 = rect  # 矩形左上，右下点坐标
        plt.plot([x0, x0], [y0, y1], 'k-')
        plt.plot([x0, x1], [y0, y0], 'k-')
        plt.plot([x0, x1], [y1, y1], 'k-')
        plt.plot([x1, x1], [y0, y1], 'k-')

    for center in cycList:
        num_points = 500  # 绘制精度
        cirLons = []
        cirLats = []
        assert radius > 0
        for i in range(num_points):
            angle = 2 * math.pi * i / num_points
            azimuth = angle * (180 / math.pi)  # 将弧度转换为度（但这不是正确的方位角计算方法）
            destination = geodesic(kilometers=radius).destination((center[1], center[0]), azimuth)
            lat, lon = destination.latitude, destination.longitude
            cirLons.append(lon)
            cirLats.append(lat)
        cirLons.append(cirLons[0])
        cirLats.append(cirLats[0])
        plt.plot(cirLons, cirLats, 'k-')

    if len(drawData["geometry"]) != 0:
        drawData = gpd.GeoDataFrame(drawData, geometry="geometry", crs=4326)
        drawData.plot(figsize=(8, 8), ax=ax)

    ctx.add_basemap(ax, source=r"http://wprd04.is.autonavi.com/appmaptile?lang=zh_cn&size=1&style=7&x={x}&y={y}&z={z}",
                    reset_extent=False, crs="epsg:4326", alpha=1)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def Add_serverType(serveType: str, maxUse: int, QPS: int, updatePeriod: str):
    # key文件增加新的服务类型
    with open("key.json", "r", encoding="utf-8") as keyFile:
        keyPool = json.load(keyFile)
    curT = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    assert updatePeriod == "day" or updatePeriod == "month"
    newServe = {"cur": maxUse, "max": maxUse, "QPS": QPS, "update period": updatePeriod, "last update": curT}
    for key in keyPool.keys():
        keyPool[key][serveType] = newServe
    with open("key.json", "w", encoding="utf-8") as keyFile:
        json.dump(keyPool, keyFile, ensure_ascii=False, indent=4)


def Add_key(keyLists: list):
    with open("key.json", "r", encoding="utf-8") as keyFile:
        keyPool = json.load(keyFile)

    curT = datetime.now()
    first_key = next(iter(keyPool))
    for newKey in keyLists:
        assert newKey not in keyPool.keys()
        dictList = []
        for key, item in keyPool[first_key].items():
            defaultItem = copy.deepcopy(item)  # 深拷贝
            defaultItem["cur"] = defaultItem["max"]
            defaultItem["last update"] = curT.strftime("%Y-%m-%d-%H-%M-%S")
            dictList.append(defaultItem)
        keyPool[newKey] = dictList

    with open("key.json", "w", encoding="utf-8") as keyFile:
        json.dump(keyPool, keyFile, ensure_ascii=False, indent=4)


def Obtain_key(serveType: str, queryNum: int):
    # 从key文件搜索可用的key
    with open("key.json", "r", encoding="utf-8") as keyFile:
        keyPool = json.load(keyFile)

    # 更新使用次数
    curT = datetime.now()
    for key, val in keyPool.items():
        for subKey, subVal in val.items():
            lastT = datetime.strptime(subVal["last update"], "%Y-%m-%d-%H-%M-%S")
            if subVal["update period"] == "month":
                if curT.year > lastT.year or (curT.year == lastT.year and curT.month > lastT.month):  # new month
                    subVal["cur"] = subVal["max"]
                    subVal["last update"] = curT.strftime("%Y-%m-%d-%H-%M-%S")
            if subVal["update period"] == "day":
                if curT.year > lastT.year or (curT.year == lastT.year and curT.month > lastT.month) or (
                        curT.year == lastT.year and curT.month == lastT.month and curT.day > lastT.day):  # new day
                    subVal["cur"] = subVal["max"]
                    subVal["last update"] = curT.strftime("%Y-%m-%d-%H-%M-%S")
    # 寻找可用key
    keyVal = ""
    QPS = 0
    for key, val in keyPool.items():
        assert serveType in val.keys()
        if val[serveType]["cur"] != 0:
            val[serveType]["cur"] -= 1
            keyVal = key
            QPS = val[serveType]["QPS"]
            break

    assert keyVal != "" and QPS != 0

    # 避免并发量太大
    queryNum += 1
    if queryNum == QPS:
        queryNum = 0
        sleep(1)

    with open("key.json", "w", encoding="utf-8") as keyFile:
        json.dump(keyPool, keyFile, ensure_ascii=False, indent=4)

    return keyVal, queryNum


if __name__ == '__main__':
    # Add_serverType("Test")
    newKeys = ["f8d5015957c7dccddd412a8c0482cc98", "e4eace61cbce6e4dd1e865970c250f27"]
    Add_key(newKeys)
    print()
