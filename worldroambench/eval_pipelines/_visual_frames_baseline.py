import torch, av
from tqdm import tqdm
import torchvision.transforms as transforms
from torchvision.transforms import Compose, Resize, CenterCrop, Normalize, InterpolationMode
from torchvision.transforms import functional as F
BICUBIC=InterpolationMode.BICUBIC
def clip_transform_Image(n_px):
    return Compose([
        Resize(n_px, interpolation=BICUBIC, antialias=False),
        CenterCrop(n_px),

        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

def transform_image(images):


    b, c, h, w = images.size()
    if h * 1280 == w * 720:
        images = transforms.Resize(size=(720, 1280), antialias=False)(images)
        return images / 255.0
    else:
        scale = max(1280.0/w, 720.0/h)
        images = transforms.Resize(size=(round(h*scale), round(w*scale)), antialias=False)(images)
        images = F.center_crop(images, (720, 1280))
        return images / 255.0

class VideoStreamReader:

    def __init__(self, video_path, start_frame=0, total_frames=None):
        self.video_path = video_path
        self.container = av.open(video_path)
        self.video_stream = self.container.streams.video[0]

        stream_total_frames = self.video_stream.frames
        self.total_frames = stream_total_frames if total_frames is None else total_frames
        self.current_pos = start_frame
        self.yielder = self.container.decode(video=0)
        tqdm.write(f"[VideoStreamReader] {video_path}: stream_total={stream_total_frames}, start_frame={start_frame}, total_frames={self.total_frames}")

        if start_frame > 0:
            tqdm.write(f"[VideoStreamReader] Skipping {start_frame} frames...")
            for _ in range(start_frame):
                frame = next(self.yielder, None)
                if frame is None:
                    break

    def read_batch(self, batch_size):

        if self.current_pos >= self.total_frames:
            return True, None

        frames_to_read = min(batch_size, self.total_frames - self.current_pos)
        frames_list = []

        for i in range(frames_to_read):
            try:
                frame = next(self.yielder, None)
            except Exception as e:
                tqdm.write(f"[VideoStreamReader] ERROR: Exception at read_batch frame {i}/{frames_to_read}, current_pos={self.current_pos}: {e}")
            if frame is None:
                break
            self.current_pos += 1
            frames_list.append(torch.from_numpy(frame.to_rgb().to_ndarray()).float())

        if not frames_list:
            return True, None

        frames_tensor = torch.stack(frames_list).permute(0, 3, 1, 2)
        frames_tensor = transform_image(frames_tensor)

        is_ended = self.current_pos >= self.total_frames
        frames_tensor = torch.clamp(frames_tensor, 0.0, 1.0)
        return is_ended, frames_tensor

    def __del__(self):
        if hasattr(self, 'container'):
            self.container.close()
