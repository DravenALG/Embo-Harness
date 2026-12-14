- During execution, call `sam3(prompt, view)` to segment a short object description
  in one RGB camera from the current observation. Use the camera name shown by
  `observe()`, for example `sam3(prompt="red block", view="wrist_image")`.
  The tool returns a numbered mask overlay and matching instance IDs, confidence
  scores, and `bbox_xyxy` pixel coordinates (origin at the top left) in that image.
  IDs apply to this query only. An empty list means no matches. The query consumes
  no control steps.
