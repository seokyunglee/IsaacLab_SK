import omni.usd
import omni.kit.commands

# Script 노드의 상태를 저장할 변수 (OmniGraph에서는 self/context 권장, 여기선 예시로 global 사용)
job_start_time1 = None  # 작업 시작 시각(시뮬레이션 시간)

# compute 함수: simulation_time을 입력으로 받음
def compute(db):
    global job_start_time1
    simulation_time = db.inputs.simulation_time
    server_prim_path = "/World/Server1"
    stage = omni.usd.get_context().get_stage()
    server_prim = stage.GetPrimAtPath(server_prim_path)
    if not server_prim:
        db.log_error(f"Server prim {server_prim_path} not found.")
        return False

    # 속성 가져오기
    state_attr = server_prim.GetAttribute("state")
    queue_attr = server_prim.GetAttribute("queue")
    processing_time_attr = server_prim.GetAttribute("processing_time")  # 작업 소요 시간(예: 180)
    current_job_attr = server_prim.GetAttribute("current_job")
    remaining_time_attr = server_prim.GetAttribute("remaining_time")

    
    state = state_attr.Get() if state_attr else "idle"
    queue = list(queue_attr.Get() or [])
    processing_time = processing_time_attr.Get() or 180  # 기본값 180초
    current_job = current_job_attr.Get() if current_job_attr else ""

    # 상태별 로직
    if state == "idle" and queue:
        # 작업 시작: queue에서 잡 pop, current_job에 저장
        job_name = queue.pop(0)
        queue_attr.Set(queue)
        state_attr.Set("busy")
        job_start_time1 = simulation_time  # 작업 시작 시각을 변수에 저장
        if current_job_attr:
            current_job_attr.Set(job_name)
        db.log_info(f"Started processing {job_name}")
        if remaining_time_attr:
            remaining_time_attr.Set(processing_time)

    elif state == "busy":
        if job_start_time1 is not None:
            elapsed = simulation_time - job_start_time1
            remaining = max(0, processing_time - elapsed)
            if remaining_time_attr:
                remaining_time_attr.Set(remaining)
            if elapsed >= processing_time:
                # 작업 완료 처리
                job_name = current_job
                if job_name:
                    job_prim = stage.GetPrimAtPath(f"/World/{job_name}")
                    if job_prim: #rename
                        omni.kit.commands.execute(
                            'MovePrim',
                            path_from=job_prim.GetPath(),
                            path_to=f"/World/{job_name}_complete"
                            )
                        new_prim_path = f"/World/{job_name}_complete"
                        new_job_prim = stage.GetPrimAtPath(new_prim_path)
                        if new_job_prim:
                            # 3. 위치 변경: xformOp:translate 속성 설정
                            translate_attr = new_job_prim.GetAttribute("xformOp:translate")
                            translate_attr.Set((-6.0, 0.0, 0.5))
                    db.log_info(f"Finished {job_name}")
                state_attr.Set("idle")
                job_start_time1 = None  # 작업 종료 시 초기화
                if current_job_attr:
                    current_job_attr.Set("")
                if remaining_time_attr:
                    remaining_time_attr.Set(0.0)
        else:
            # 만약 job_start_time이 None이면 남은 시간 0으로 처리
            if remaining_time_attr:
                remaining_time_attr.Set(0.0)
    else:
        # idle 상태일 때 남은 처리시간은 0
        if remaining_time_attr:
            remaining_time_attr.Set(0.0)
    return True
