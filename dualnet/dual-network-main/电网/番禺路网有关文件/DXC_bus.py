import json
import requests
import pandas as pd
from Levenshtein import distance as levenshtein_distance
from geopy.distance import great_circle
from Function import Obtain_key


def Get_stops():
    results = {}
    staInfos = pd.read_excel("Daxuecheng/Stop/DXC_Station_Unique.xlsx")
    for index, row in staInfos.iterrows():
        results[row["sta_ID"]] = {"Arc_ID": row["Arc_ID"], "sta": row["sta"], "lat": row["lat"], "lon": row["lon"]}
    return results


def Get_ods(timeList: list):
    results = {}
    allInfo = pd.read_excel("Daxuecheng/Card/DXC_OD_0911_MP.xlsx")
    count = 0
    for index, row in allInfo.iterrows():
        upTime = row["UPTIME"]
        downTime = row["DOWNTIME"]
        if upTime.hour in timeList:
            results[count] = {"UPBST": row["UPBST"], "UP_STA_ID": row["UP_STA_ID"], "DOWNBST": row["DOWNBST"],
                              "DOWN_STA_ID": row["DOWN_STA_ID"], "UPTIME": upTime.strftime("%H:%M:%S"),
                              "DOWNTIME": downTime.strftime("%H:%M:%S")}
            count += 1
    return results


def Get_busStop():
    # 2017年站点名称作为关键词搜索当前bus stop
    stopInfos = Get_stops()
    stopData = {}

    queryNum = 0
    for key, val in stopInfos.items():
        print(key, val)
        GDKey, queryNum = Obtain_key("busStopKW", queryNum)
        url = "https://restapi.amap.com/v3/bus/stopname?key={}&city=440113&keywords={}".format(GDKey, val["sta"])
        response = requests.get(url).json()
        assert response["status"] == "1"
        for stop in response["busstops"]:
            stopID = stop["id"]
            stopName = stop["name"]
            location = stop["location"]
            print(stopID, stopName, location)
            stopData[stopID] = stop

    stopDataList = [v for k, v in stopData.items()]
    stopDataList.sort(key=lambda x: x["name"])

    # 写入文件
    outName = "busStop-Raw.json"
    with open(outName, "w", encoding="utf-8") as f:
        json.dump(stopData, f, ensure_ascii=False, indent=4)


def Stop_name_map():
    # 只返回一个粗略的映射，需要进行手动调整
    ODInfos = Get_ods([6, 7, 8, 9])
    oldStops = []
    for key, value in ODInfos.items():
        if value["UPBST"] not in oldStops:
            oldStops.append(value["UPBST"])
        if value["DOWNBST"] not in oldStops:
            oldStops.append(value["DOWNBST"])
        if value["UPBST"] == value["DOWNBST"]:
            print(key, value)
    oldStops.sort()

    newStops = []
    with open("busStop-Raw.json", "r", encoding="utf-8") as f:
        bsData = json.load(f)
    for item in bsData:
        newStops.append(item["name"])
    newStops.sort()

    nameMap = {}
    for stop in oldStops:
        most_similar = min(newStops, key=lambda x: levenshtein_distance(stop, x))
        print(f"'{stop}' 最相似的是: '{most_similar}'")
        nameMap[stop] = most_similar

    with open("nameMap.json", "w", encoding="utf-8") as f:
        json.dump(nameMap, f, ensure_ascii=False, indent=4)
    print(oldStops)
    print(newStops)


def OD_filter():
    with open("nameMap.json", "r", encoding="utf-8") as f:
        mapData = json.load(f)

    odData = pd.read_excel("Daxuecheng/Card/DXC_OD_0911_MP.xlsx")
    filtered_od = odData[odData['UPBST'].isin(mapData.keys()) & odData['DOWNBST'].isin(mapData.keys())]
    for index, row in filtered_od.iterrows():
        upStop = row["UPBST"]
        downStop = row["DOWNBST"]
        print(upStop, downStop)
        assert upStop in mapData.keys() and downStop in mapData.keys()
        filtered_od.at[index, "UPBST"] = mapData[upStop]
        filtered_od.at[index, "DOWNBST"] = mapData[downStop]

    filtered_od.to_excel('OD.xlsx', index=True)


def Get_busLine():
    with open("busStop-Raw.json", "r", encoding="utf-8") as f:
        bsData = json.load(f)

    busLine = []
    for stop in bsData:
        item = bsData[stop]
        for line in item["buslines"]:
            if line["id"] not in busLine:
                busLine.append(line["id"])

    allData = []
    queryNum = 0
    for line in busLine:
        GDKey, queryNum = Obtain_key("busLineID", queryNum)
        url = "https://restapi.amap.com/v3/bus/lineid?key={}&id={}&extensions=all".format(GDKey, line)
        response = requests.get(url).json()
        assert response["status"] == "1"
        for lineData in response["buslines"]:
            allData[lineData["id"]] = {"name": lineData["name"], "polyline": lineData["polyline"],
                                       "busstops": lineData["busstops"]}

    with open("busLine.json", "w", encoding="utf-8") as f:
        json.dump(allData, f, ensure_ascii=False, indent=4)


def Find_seq(loc1: str, loc2: str, polylineStr: str):
    coordinates = polylineStr.split(';')
    # Find indices of loc1 and loc2
    try:
        index_loc1 = coordinates.index(loc1)
        index_loc2 = coordinates.index(loc2)
    except ValueError:
        return "Not found"

    start_index = min(index_loc1, index_loc2)
    end_index = max(index_loc1, index_loc2)
    substring = coordinates[start_index:end_index + 1]
    if index_loc1 > index_loc2:
        substring = substring[::-1]  # Reverse the list if loc2 comes before loc1

    return ';'.join(substring)


def Get_pl_dist(polylineStr: str):
    totalDist = 0
    polylineStr = polylineStr.split(";")
    for i in range(1, len(polylineStr)):
        lastPoint = list(map(float, polylineStr[i - 1].split(',')))[::-1]
        curPoint = list(map(float, polylineStr[i].split(',')))[::-1]
        tempDist = great_circle(lastPoint, curPoint).meters
        totalDist += tempDist
    return totalDist


def Check_location():
    with open("DXC_busStop.json", "r", encoding="utf-8") as f:
        bsData = json.load(f)

    with open("busLine.json", "r", encoding="utf-8") as f:
        lineData = json.load(f)

    adjMatrix = {}
    neededStop = []
    id_name_map = {}

    pair = 0
    for stop in bsData:
        assert stop["id"] not in neededStop
        id_name_map[stop["id"]] = stop["name"]
        neededStop.append(stop["id"])
        adjMatrix[stop["id"]] = []
        for adj in stop["adj"]:
            adjID = adj["id"]
            pair += 1
            if adjID not in adjMatrix[stop["id"]]:
                adjMatrix[stop["id"]].append(adjID)

    polylines = []
    id_location_map = {}
    for line in lineData:
        for key, value in line.items():
            polylines.append(value["polyline"])
            for stop in value["busstops"]:
                if stop["id"] in neededStop:
                    geo = stop["location"]
                    if stop["id"] not in id_location_map.keys():
                        id_location_map[stop["id"]] = [geo]
                    elif geo not in id_location_map[stop["id"]]:
                        id_location_map[stop["id"]].append(geo)

    distMatrix = {}
    for key, value in adjMatrix.items():
        keyGeos = id_location_map[key]
        finalGeo1 = keyGeos[0]

        for adj in value:
            minInfo = [1000000]
            adjGeos = id_location_map[adj]
            finalGeo2 = adjGeos[0]

            for kg in keyGeos:
                for ag in adjGeos:
                    for pl in polylines:
                        seq = Find_seq(kg, ag, pl)
                        if seq != "Not found":
                            dist = Get_pl_dist(seq)
                            if dist < minInfo[0]:
                                minInfo = [dist, kg, ag, seq]

            if type(minInfo[-1]) is str:
                seq = minInfo[-1].split(';')

                if finalGeo1 in seq:
                    idx1 = seq.index(finalGeo1)
                    seq = seq[idx1:]
                else:
                    seq[0] = finalGeo1

                if finalGeo2 in seq:
                    idx2 = seq.index(finalGeo2)
                    seq = seq[:idx2 + 1]
                else:
                    seq[-1] = finalGeo2

                reverseSeq = seq[::-1]
                seq = ";".join(seq)
                reverseSeq = ";".join(reverseSeq)
                dist = round(Get_pl_dist(seq), 2)
                pairID1 = key + adj
                pairID2 = adj + key

                if pairID1 not in distMatrix.keys():
                    distMatrix[pairID1] = (dist, seq)
                    distMatrix[pairID2] = (dist, reverseSeq)
                if dist < distMatrix[pairID1][0]:
                    distMatrix[pairID1] = (dist, seq)
                    distMatrix[pairID2] = (dist, reverseSeq)

    for stop in bsData:
        stop["location"] = id_location_map[stop["id"]][0]

    newPair = 0
    for stop in bsData:
        newAdj = []
        for adj in stop["adj"]:
            pairID1 = stop["id"] + adj["id"]
            if pairID1 in distMatrix.keys():
                (dist, seq) = distMatrix[pairID1]
                print(stop["name"], stop["location"], adj["name"], adj["location"])
                print(dist, seq)
                assert seq.startswith(stop["location"]) and seq.endswith(id_location_map[adj["id"]][0])
                newAdj.append(
                    {"id": adj["id"], "name": adj["name"], "location": id_location_map[adj["id"]][0], "dist": dist,
                     "polyline": seq})
            else:
                # 综合商业北区 -> 华师附属大学城小学
                assert pairID1 == "BV11069600BV10013797" or pairID1 == "BV10013797BV11069600"
                pl = "113.386146,23.060138;113.38591,23.059699;113.38604,23.059809;113.386577,23.060302;113.386714,23.060425;113.386995,23.060678;113.387376,23.060302;113.387591,23.060088;113.388339,23.059347;113.388669,23.05902;113.388723,23.058966;113.389661,23.058028;113.390208,23.057478;113.390627,23.057057;113.390461,23.056944;113.390141,23.05673;113.390006,23.05664"
                dist = Get_pl_dist(pl)
                newAdj.append(
                    {"id": adj["id"], "name": adj["name"], "location": id_location_map[adj["id"]][0], "dist": dist,
                     "polyline": pl})

        stop["adj"] = newAdj
        newPair += len(newAdj)

    assert pair == newPair

    with open("busStop.json", "w", encoding="utf-8") as f:
        json.dump(bsData, f, ensure_ascii=False, indent=4)


if __name__ == '__main__':
    Get_busStop()
    Stop_name_map()
    # 需要手动修改nameMap
    # OD_filter()
    # Get_busLine()
    # Check_location()
