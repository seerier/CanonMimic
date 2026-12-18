"""Online retargeting: human motions from BONES-SEED, retargeted onto every training body while the policy trains.

bvh, soma, clips, calibration and producer stay torch-free and communicate with finisher and canonmimic.components
only through files. models writes the per-body files from body_generator.build. finisher turns the solver's joint
angles into library windows on the body's exact simulator model for canonmimic.components to read."""

DEPTH = 4  # files waiting per body, solved (A/) and finished (B/), on any device: with retarget.feedback_share the
#            draws use the latest clip scores, so the number waiting changes which motions a body gets
