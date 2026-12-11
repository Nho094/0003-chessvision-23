import sys, cv2, chess
from chessvision.board_warp import load_calibration
from chessvision.live import LivePipeline, load_model_checkpoint
from chessvision.decoder import board_to_states
video, calib, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
p = LivePipeline(load_model_checkpoint("runs/member_a/model.pt"), calibration=load_calibration(calib))
cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = cap.read()
w = p.calibration.warp(f); pred = p.classify_all_squares(w).argmax(1)
truth = board_to_states(chess.Board()); ten = ["trống", "trắng", "đen"]
sai = [s for s in range(64) if pred[s] != truth[s]]
print(f"đúng {64-len(sai)}/64 | sai:", [f"{chess.square_name(s)}:{ten[truth[s]]}->{ten[pred[s]]}" for s in sai])
cv2.imwrite("diag/warp_van2.jpg", w)
