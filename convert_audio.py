import subprocess
import imageio_ffmpeg

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

input_file = "audio/test.m4a"
output_file = "audio/test.wav"

command = [
    ffmpeg,
    "-i", input_file,
    "-ar", "22050",
    "-ac", "1",
    output_file,
    "-y"
]

subprocess.run(command, check=True)

print("Converted successfully!")