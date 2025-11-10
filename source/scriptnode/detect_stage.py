import omni.usd

def compute(db):
    # Server ID (string)
    my_server_id = "1"
    # Server prim path
    server_prim_path = "/World/Server1"

    # Get the USD Stage
    stage = omni.usd.get_context().get_stage()
    server_prim = stage.GetPrimAtPath(server_prim_path)
    if not server_prim:
        db.log_error(f"Server prim {server_prim_path} not found.")
        return False

    # Read the server's queue attribute (create if missing)
    queue_attr = server_prim.GetAttribute("queue")
    queue = list(queue_attr.Get() or [])
    # Traverse all prims in the stage
    for prim in stage.Traverse():
        name = prim.GetName()
        if name.startswith("Job"):  # e.g. Job1, Job2, ...
            route_attr = prim.GetAttribute("route")
            if route_attr:
                route_val = route_attr.Get()
                if str(route_val) == my_server_id:
                    if name not in queue:
                        queue.append(name)
                        db.log_info(f"Added {name} to server {my_server_id}'s queue.")

    # Update the queue attribute
    queue_attr.Set(queue)
    return True
