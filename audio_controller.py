import os


class AudioController:

    def set_volume(self, volume):

        volume = int(volume * 100)

        os.system(
            f"osascript -e 'set volume output volume {volume}'"
        )

    def mute(self):

        os.system(
            "osascript -e 'set volume with output muted'"
        )

    def unmute(self):

        os.system(
            "osascript -e 'set volume without output muted'"
        )