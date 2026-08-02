import requests
import json
from haversine import haversine
from time import sleep
from datetime import datetime
from Function import Draw, Obtain_key


def Get_sub_list(leftDownPoint: tuple, rightUpPoint: tuple):
    # 获取交通流采集的矩形坐标
    lonList = [leftDownPoint[0], rightUpPoint[0]]
    latList = [leftDownPoint[1], rightUpPoint[1]]
    totalDist = haversine(leftDownPoint[::-1], rightUpPoint[::-1])  # hav使用（纬度，经度）坐标
    print("当前区域对角线长度：{:.3f}km".format(totalDist))
    feasibleNum = 1
    while totalDist / feasibleNum > 10:
        feasibleNum += 1
    subDist = totalDist / feasibleNum
    print("划分的子区域对角线长度：{:.3f}km".format(subDist))
    for i in range(1, feasibleNum):
        lonList.append(round(i * (rightUpPoint[0] - leftDownPoint[0]) / feasibleNum + leftDownPoint[0], 6))
        latList.append(round(i * (rightUpPoint[1] - leftDownPoint[1]) / feasibleNum + leftDownPoint[1], 6))
    lonList.sort()
    latList.sort()
    rects = []
    for i in range(len(lonList) - 1):
        for j in range(len(latList) - 1):
            rects.append([lonList[i], latList[j], lonList[i + 1], latList[j + 1]])
    return rects


def Get_data(url: str):
    # 向高德发送请求获取数据
    sampleData = {}
    response = requests.get(url).json()
    print(response['status'], response['info'], response['infocode'])
    try:
        assert response['status'] == '1'
        for road in response['trafficinfo']['roads']:
            try:
                roadKey = '{}-{}'.format(road['name'], road['angle'])
                if "speed" not in road:
                    road['speed'] = -1
                sampleData[roadKey] = road
            except KeyError as e:  # 有时候可能返回缺失值，直接丢掉这条数据
                print(e, road)
    except AssertionError as e:
        print(e)
        print(response)
    return sampleData


def Get_from_rectangle(rectStr: str, GDkey: str):
    # 拼接url，获取矩形区域交通流态势
    url = 'https://restapi.amap.com/v3/traffic/status/rectangle?rectangle={}&level=6&output=json&extensions=all&key={}'
    url = url.format(rectStr, GDkey)
    print(url)
    return Get_data(url)


def Get_from_circle(center: str, GDkey: str):
    # 拼接url，获取圆形区域交通流态势
    url = 'https://restapi.amap.com/v3/traffic/status/circle?location={}&radius=5000&level=6&output=json&extensions=all&key={}'
    url = url.format(center, GDkey)
    print(url)
    return Get_data(url)


if __name__ == '__main__':
    sampleTime = 600  # 采样间隔时长，单位秒
    sampleCount = int(7 * 24 * 60 * 60 / sampleTime)  # 总采样时长一周

    # 使用（经度，纬度）坐标
    leftDown = (113.207, 22.902)
    rightUp = (113.484, 23.155)
    centers = [(113.246, 23.191), (113.344, 23.183), (113.466, 23.163), (113.491, 22.867), (113.606, 23.134),
               (113.525, 23.100)]
    rectList = Get_sub_list(leftDown, rightUp)
    Draw({}, False, [], rectList, centers, 5)

    queryNum = 0
    for count in range(sampleCount):
        allData = {}
        for rect in rectList:
            rectangle = "{},{};{},{}".format(rect[0], rect[1], rect[2], rect[3])
            curKey, queryNum = Obtain_key("rectFlow", queryNum)
            print("Find:{}".format(curKey))
            subData = Get_from_rectangle(rectangle, curKey)
            for key, val in subData.items():
                allData[key] = val

        for c in centers:
            centerStr = "{},{}".format(c[0], c[1])
            curKey, queryNum = Obtain_key("circleFlow", queryNum)
            print("Find:{}".format(curKey))
            subData = Get_from_circle(centerStr, curKey)
            for key, val in subData.items():
                allData[key] = val

        allDataList = [v for k, v in allData.items()]
        allDataList.sort(key=lambda x: x['name'])

        # 写入文件
        now = datetime.now()
        outName = "data/{}.json".format(now.strftime("%Y-%m-%d-%H-%M-%S"))
        print("Writing to {}".format(outName))
        with open(outName, 'w', encoding='utf-8') as f:
            json.dump(allDataList, f, ensure_ascii=False, indent=4)
        sleep(sampleTime)  # 等待10分钟后下一次采样
