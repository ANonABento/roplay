// RoPlay addition to QuestRealityCapture (MIT).
// H.264 MP4 writer for one passthrough camera: I420 frames in (a direct ByteBuffer from Unity's
// AsyncGPUReadback), hardware MediaCodec encoder, MediaMuxer out. No B-frames, so the MP4's frame
// order is the order frames were queued and frame i of the file is row i of the frames CSV.
// Unity compiles .java files under Assets/Plugins/Android into the Gradle build.
// NOT VERIFIED ON A HEADSET (no Unity / Quest here).

package com.roplay.capture;

import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.util.Log;

import java.io.IOException;
import java.nio.ByteBuffer;

public final class RoPlayH264Encoder {
    private static final String TAG = "RoPlayH264Encoder";
    private static final long TIMEOUT_US = 10_000;

    private final int width;
    private final int height;
    private final MediaCodec codec;
    private final MediaMuxer muxer;
    private final MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
    private final Object lock = new Object();
    private int track = -1;
    private boolean muxerStarted = false;
    private long lastPtsUs = -1;
    private int framesQueued = 0;
    private int framesWritten = 0;
    private int framesDropped = 0;
    private volatile boolean stopping = false;
    private final Thread drainThread;

    public RoPlayH264Encoder(String path, int width, int height, int fps, int bitrateBps, int keyframeIntervalS)
            throws IOException {
        this.width = width;
        this.height = height;
        MediaFormat fmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height);
        fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        fmt.setInteger(MediaFormat.KEY_BIT_RATE, bitrateBps);
        fmt.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
        fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, keyframeIntervalS);
        fmt.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0);
        fmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileHigh);
        fmt.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR);
        codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
        try {
            codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        } catch (Exception e) {  // some encoders reject High profile: fall back to the default
            Log.w(TAG, "High profile rejected, using the encoder default: " + e);
            fmt.setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileBaseline);
            codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        }
        muxer = new MediaMuxer(path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        codec.start();
        drainThread = new Thread(this::drainLoop, "RoPlayH264Drain");
        drainThread.start();
    }

    /**
     * Queues one I420 frame (Y plane, then U, then V, tightly packed). Returns the frame's index in
     * the MP4, or -1 if it was dropped (no encoder buffer free, or pts not increasing). The buffer is
     * copied before this returns.
     */
    public int queueFrame(ByteBuffer i420, long ptsUs) {
        synchronized (lock) {
            if (stopping) return -1;
            if (ptsUs <= lastPtsUs) {
                framesDropped++;
                return -1;
            }
            int idx = codec.dequeueInputBuffer(TIMEOUT_US);
            if (idx < 0) {
                framesDropped++;
                return -1;
            }
            Image img = codec.getInputImage(idx);
            if (img == null) {
                codec.queueInputBuffer(idx, 0, 0, ptsUs, 0);
                framesDropped++;
                return -1;
            }
            copyI420(i420, img);
            codec.queueInputBuffer(idx, 0, width * height * 3 / 2, ptsUs, 0);
            lastPtsUs = ptsUs;
            return framesQueued++;
        }
    }

    private void copyI420(ByteBuffer src, Image img) {
        Image.Plane[] planes = img.getPlanes();
        int[] w = {width, width / 2, width / 2};
        int[] h = {height, height / 2, height / 2};
        int offset = 0;
        for (int p = 0; p < 3; p++) {
            ByteBuffer dst = planes[p].getBuffer();
            int rowStride = planes[p].getRowStride();
            int pixStride = planes[p].getPixelStride();
            for (int y = 0; y < h[p]; y++) {
                int srcRow = offset + y * w[p];
                if (pixStride == 1) {
                    ByteBuffer row = src.duplicate();
                    row.position(srcRow);
                    row.limit(srcRow + w[p]);
                    dst.position(y * rowStride);
                    dst.put(row);
                } else {  // semi-planar layouts: U and V interleaved, write sample by sample
                    for (int x = 0; x < w[p]; x++) {
                        dst.put(y * rowStride + x * pixStride, src.get(srcRow + x));
                    }
                }
            }
            offset += w[p] * h[p];
        }
    }

    private void drainLoop() {
        while (true) {
            int idx;
            try {
                idx = codec.dequeueOutputBuffer(info, TIMEOUT_US);
            } catch (IllegalStateException e) {
                return;
            }
            if (idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                synchronized (lock) {
                    track = muxer.addTrack(codec.getOutputFormat());
                    muxer.start();
                    muxerStarted = true;
                }
            } else if (idx >= 0) {
                ByteBuffer out = codec.getOutputBuffer(idx);
                boolean config = (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0;
                if (out != null && info.size > 0 && !config && muxerStarted) {
                    out.position(info.offset);
                    out.limit(info.offset + info.size);
                    muxer.writeSampleData(track, out, info);
                    framesWritten++;
                }
                codec.releaseOutputBuffer(idx, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) return;
            }
        }
    }

    /** Ends the stream, finishes the MP4. Returns "queued,written,dropped". */
    public String stop() {
        synchronized (lock) {
            stopping = true;
            int idx = codec.dequeueInputBuffer(500_000);
            if (idx >= 0) {
                codec.queueInputBuffer(idx, 0, 0, Math.max(0, lastPtsUs + 1), MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            } else {
                Log.w(TAG, "no input buffer for end-of-stream; the last frames may be lost");
            }
        }
        try {
            drainThread.join(3000);
        } catch (InterruptedException ignored) {
        }
        try {
            codec.stop();
        } catch (Exception e) {
            Log.w(TAG, "codec.stop: " + e);
        }
        codec.release();
        try {
            if (muxerStarted) muxer.stop();
        } catch (Exception e) {
            Log.e(TAG, "muxer.stop: " + e);
        }
        muxer.release();
        return framesQueued + "," + framesWritten + "," + framesDropped;
    }
}
