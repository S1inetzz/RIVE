def faster(e):
    setup = e.setup_scene

    def warmup():
        mgr = e.obs_manager
        capture = mgr.render_for_capture
        obs = mgr.get_obs
        simulate = e.sim_step
        n = [0]

        def render(*a, **kw):
            n[0] += 1
            if n[0] > 37:
                return capture(*a, **kw)

        def get(*a, **kw):
            if n[0] > 37:
                return obs(*a, **kw)
            return []

        mgr.render_for_capture = render
        mgr.get_obs = get
        e.sim_step = lambda *a, **kw: simulate(render=False)
        try:
            setup()
        finally:
            mgr.render_for_capture = capture
            mgr.get_obs = obs
            e.sim_step = simulate

    e.setup_scene = warmup
