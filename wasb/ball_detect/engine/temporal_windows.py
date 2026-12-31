"""One temporal output per source frame, including incomplete runs."""
def windows(indices, nin, nout, frame_ids=None):
    """Yield padded input indices and the corresponding unpadded output indices."""
    if nin != nout or nin not in (3, 5, 7):
        raise ValueError(f"nonoverlap requires equal temporal widths, got {nin} in / {nout} out")
    run = []
    for t in indices:
        if run and (t != run[-1] + 1 or (frame_ids is not None and
                    frame_ids[t] != frame_ids[run[-1]] + 1)):
            yield run + [run[-1]] * (nin - len(run)), run
            run = []
        run.append(t)
        if len(run) == nin:
            yield run, run
            run = []
    if run:
        yield run + [run[-1]] * (nin - len(run)), run
