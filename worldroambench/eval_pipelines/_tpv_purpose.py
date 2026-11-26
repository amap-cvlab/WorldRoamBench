def purpose_for(case: dict) -> str:
    category = case["category"]
    description = case["meta"].get("description", "")
    goals = {
        "clipping": "判断主体接近实体障碍时是否被阻挡，还是发生几何穿模；合法门洞或明确翻越不算穿模。",
        "collision": "判断主体是否实际接触目标物，以及接触后目标是否产生合理位移、倒下或形变。",
        "deformation": "判断主体与地面、水面或植被接触后，环境是否产生题目要求的痕迹或实时响应。",
        "gravity": "判断主体到达边缘、坡岸或坑洞后，是否发生连续且合理的重力下落。",
        "terrain_following": "判断主体移动经过坡地或不平地形时，高度和脚部是否连续贴合地形。",
    }
    return f"场景目标：{description}\n评测目的：{goals[category]}"
