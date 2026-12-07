# Chained ESP32-S3 Tiny LLM

<<<<<<< HEAD
A distributed 3-node inference pipeline running an 86.5M parameter LLaMA-style transformer across three ESP32-S3 (N16R8) microcontrollers over a 921,600 baud UART ring. The model is fine-tuned to produce Gordon Ramsay-style roasts in response to compiler and runtime errors sent over serial.
=======
This project is a distributed 3-node inference pipeline running an 86.5M parameter LLaMA-style transformer across three ESP32-S3 (N16R8) microcontrollers, connected together over a 921,600 baud UART ring. The model is fine-tuned to generate responses whenever you feed it compiler or runtime errors over serial.
>>>>>>> 1e8ef99733fec713dd1061598372db11f1050b4d

---

## How It Actually Works

Trying to cram an 86.5M parameter transformer onto tiny microcontrollers isn't just a storage problem, as it is rather a hardware MMU mapping headache:
- In standard float32, 86.5M parameters eat up around 346 MB. Dropping down to 4-bit (Q4_0) brings those weights down to roughly 43.3 MB, which is way more manageable.
- Each ESP32-S3 (N16R8) board only comes with 16 MB of SPI flash and 8 MB of octal PSRAM.
- Even worse, the ESP32-S3 hardware MMU data cache can only map 3 to 4 MB of flash into virtual memory at any given time. If you try calling `esp_partition_mmap` on a partition larger than that, it immediately throws an `ESP_ERR_NO_MEM` error, which was truly a pain to work around at first.

To actually fit and run this thing across three separate boards, I broke the workload down like this:
1. **Pipeline Parallelism**: The 12 transformer layers are split evenly across the 3 boards (4 layers per node), where hidden state vectors get passed sequentially around a unidirectional UART ring.
2. **Channel-Wise 4-bit Quantization (Q4_0)**: Every weight matrix gets quantized down to signed 4-bit nibbles with per-row float32 scale factors. The inner matrix multiplication runs fast integer multiply-accumulate operations, multiplying by the row scale just once per output element.
3. **Flash-to-PSRAM Layer Paging**: Instead of relying on `mmap` (which kept crashing on me), each node allocates a 3.57 MB layer buffer in PSRAM and uses `esp_partition_read` to page layer weights straight from SPI flash on demand, taking roughly 120 ms per layer read.
4. **PSRAM Key-Value (KV) Cache**: Each node carves out 1.5 MB in PSRAM for multi-head attention key and value caches across its assigned layers. I also sync the sequence position (`pos`) across all three boards inside the packet header so the tokens don't drift out of alignment.
5. **Framed UART Protocol**: Serial transmission uses a custom 6-byte sync header (`0xA5 0x5A`, packet type, token sequence position, and payload length) running at 921,600 baud to stop byte drift and UART FIFO desynchronization before it ruins a generation.

---

## Architecture

```
                       +----------------------------------+
                       |        USB Serial Terminal       |
                       +----------------+-----------------+
                                        |
                                        v
               +--------------------------------------------------+
               |                Node 1 (Head Node)                |
               | - USB CDC Serial RX/TX                           |
               | - SentencePiece BPE tokenizer/detokenizer (2048) |
               | - Embedding table (2048 x 768)                   |
               | - Transformer layers 0 to 3                      |
               | - PSRAM KV cache (layers 0-3)                    |
               +------------------------+-------------------------+
                                        | TX (GPIO 17) -> RX (GPIO 18)
                                        | 921,600 baud
                                        v
               +--------------------------------------------------+
               |                Node 2 (Body Node)                |
               | - Transformer layers 4 to 7                      |
               | - PSRAM KV cache (layers 4-7)                    |
               | - Rotary position embeddings (RoPE)              |
               +------------------------+-------------------------+
                                        | TX (GPIO 17) -> RX (GPIO 18)
                                        | 921,600 baud
                                        v
               +--------------------------------------------------+
               |                Node 3 (Tail Node)                |
               | - Transformer layers 8 to 11                     |
               | - PSRAM KV cache (layers 8-11)                   |
               | - Final RMSNorm                                  |
               | - Classifier head (768 -> 2048)                  |
               | - Temperature sampling                           |
               +------------------------+-------------------------+
                                        | TX (GPIO 17) -> RX (GPIO 18)
                                        | 921,600 baud (Token ID)
                                        v
                              (Returns to Node 1)
```

### UART Packet Framing
```
[0xA5] [0x5A] [TYPE] [POS] [LEN_HI] [LEN_LO] [PAYLOAD ...]
```
- `0xA5 0x5A`: Synchronization header to catch the start of a frame.
- `TYPE`: `0x01` (ping), `0x02` (layer activations, 3072 bytes FP32), `0x03` (sampled token ID).
- `POS`: Current token sequence position (`0..63`) for KV cache indexing.
- `LEN_HI` / `LEN_LO`: 16-bit payload length.

---

## Model Specifications

| Parameter | Value |
| :--- | :--- |
| Architecture | Decoder-only Transformer (LLaMA / Mistral style) |
| Parameters | 86,512,128 (~86.5M) |
| Hidden Dimension (`dim`) | 768 |
| Feed-Forward Dimension (`hidden_dim`) | 2048 (SwiGLU) |
| Total Layers | 12 (4 layers per node) |
| Attention Heads | 12 query / 12 key-value (`head_dim = 64`) |
| Context Window | 256 tokens max (KV cache sized to 64 tokens on device) |
| Vocabulary Size | 2,048 tokens (SentencePiece BPE) |
| Normalization | RMSNorm (`eps = 1e-5`) |
| Positional Encoding | Rotary Position Embeddings (RoPE) |
| Quantization | Channel-wise 4-bit (Q4_0), signed offset with FP32 row scales |

---

## Hardware and Wiring

### What You Need
- 3x ESP32-S3-DevKitC-1 (N16R8: 16MB Flash, 8MB Octal PSRAM)
- Connecting jumper wires
- Shared 5V and GND bus
- Single USB-C cable (connected directly to Node 1)

### Ring Data Wiring
Hook up the GPIOs in a closed loop:
- **Node 1 TX (GPIO 17)** -> **Node 2 RX (GPIO 18)**
- **Node 2 TX (GPIO 17)** -> **Node 3 RX (GPIO 18)**
- **Node 3 TX (GPIO 17)** -> **Node 1 RX (GPIO 18)**

### Power Distribution
- Tie the **GND** pins of all three boards together.
- Tie the **5V / VIN** pins of all three boards together on a common rail.
- Plug your USB-C cable into **Node 1**. Node 1 powers the whole rail and handles all interactive serial communication with your PC.

---

## Flashing Instructions

### Method 1: Automated Script (upload_cluster.py)

Flashing three boards manually every time you tweak a line of C++ gets old fast, so I wrote a script that handles board detection, build artifacts, and flashing modes automatically:

```bash
# On Windows, just run the batch script or call Python directly:
flash.bat
# or:
py upload_cluster.py
```

The script gives you two modes:
1. **Mode 1: Fast Firmware Update (default)**: Flashes only the bootloader, partition table, and firmware binary, taking about 3 seconds per board. Use this whenever you make code changes.
2. **Mode 2: Full Flash**: Flashes the firmware plus the massive 14MB model partition (`node1.bin`, `node2.bin`, `node3.bin`) to flash offset `0x13c000`, which takes around 2 minutes per board. You only need this when setting up fresh boards or updating model weights.

Just follow the on-screen prompts to plug in Node 1, Node 2, and Node 3 one by one.

### Method 2: Manual PlatformIO CLI

If you want to build and flash each node yourself:

```bash
# Node 1
pio run -e node1 -t upload --upload-port COM_PORT

# Node 2
pio run -e node2 -t upload --upload-port COM_PORT

# Node 3
pio run -e node3 -t upload --upload-port COM_PORT
```

To flash the 14MB model partitions manually via `esptool`:

```bash
esptool.py --chip esp32s3 -p COM_PORT --baud 921600 write_flash --flash_mode dio --flash_freq 40m 0x13c000 nodeX.bin
```

---

## Running the Cluster

1. Plug the USB-C cable into **Node 1**.
2. Open your serial monitor at **115,200 baud** with line endings set to **Both NL & CR** or **Newline**.
3. **Power Buffer**: Node 1 counts down 15 seconds so Nodes 2 and 3 have time to boot up and stabilize on the shared 5V bus. You can hit `ENTER` at any time if you want to skip the wait.
4. Once the ring ping passes, the prompt will pop up.
5. Type in any compiler error or runtime exception and hit enter to generate a response.

### Example Console Session

```text
========================================================
     ESP32-S3 NODE 1 INITIALIZING
========================================================
[Node 1] Locating model partition on flash...
[Node 1] Model Config: dim=768, hidden=2048, layers=4, heads=12, vocab=2048
[Node 1] Weights loaded into PSRAM! Free PSRAM: 3758 KB

========================================================
     ESP32-S3 CLUSTER STARTUP BUFFER (15 SECONDS)
========================================================
[Node 1] Giving Node 2 & Node 3 time to power on and boot...
[Node 1] (Press ENTER in Serial Monitor anytime to skip wait)

[Node 1] Checking cluster ring in 15 seconds...
[Node 1] Buffer skipped by user!

[Node 1] Testing ring link (Node 1 -> Node 2 -> Node 3 -> Node 1)...
[Node 1] Pinging ring (Attempt 1/5)... PASSED!

========================================================
  [+] SUCCESS: ALL 3 ESP32-S3 NODES LINKED IN THE RING! 
========================================================
Ring pipeline: Node 1 -> Node 2 -> Node 3 -> Node 1 is ACTIVE.

========================================================
     ESP32-S3 TINY LLM CLUSTER READY!         
========================================================
How to use: Type an error into Serial Monitor & hit ENTER.
Examples:   'NullPointerException' or 'SyntaxError' or 'panic'

> NullPointerException
[Tiny LLM]: NullPointerException detected: an uninitialized or null object reference was accessed at runtime. Verify your variable initialization before calling methods on it.
```

---

## Training and Weight Export Pipeline

If you want to retrain the model from scratch or tweak the dataset, run the pipeline in this order:

```bash
# 1. Generate synthetic training dataset (300,000 samples)
py generate_dataset.py

# 2. Train custom 2048-token SentencePiece tokenizer
py gen_vocab.py

# 3. Train the transformer in PyTorch
py train_tiny_llm.py

# 4. Quantize to 4-bit (Q4_0) and split into node partitions
py split_model.py my_fine_tuned_model.bin
```

---

## Repository Structure

```
chained_esp32s3_tiny_llm/
├── flash.bat              # Shortcut for Windows cluster flashing
├── upload_cluster.py      # Automated flasher script (Fast and Full modes)
├── platformio.ini         # PlatformIO build configuration for all 3 nodes
├── partitions.csv         # 16MB partition table layout
├── PROJECT_OVERVIEW.txt   # Detailed technical documentation and bug chronicle
├── README.md              # Project overview and setup instructions
│
├── main/
│   ├── main.cpp           # Node firmware (layer paging, KV cache, ring pipeline)
│   ├── vocab.h            # Static vocabulary lookup table
│   └── CMakeLists.txt     # ESP-IDF component file
│
├── llama2.c/
│   ├── model.py           # Transformer architecture (RMSNorm, RoPE, SwiGLU)
│   └── train.py           # PyTorch training loop
│
├── generate_dataset.py    # Synthetic training dataset generator
├── gen_vocab.py           # SentencePiece vocabulary generator
├── train_tiny_llm.py      # Training script for 86.5M parameter model
├── split_model.py         # 4-bit quantizer and cluster slicing script
└── test_insults.py        # Host-side validation test script
```

---

## Further Reading

If you want to read the full deep dive covering low-level math derivations, assembly inner loops, memory layouts, and all the messy hardware and RTOS bugs I had to fix along the way (like task watchdog resets, MMU cache limits, and UART framing desynchronization), check out [PROJECT_OVERVIEW.txt](file:///c:/Users/Y_M/Documents/chained_esp32s3_tiny_llm/PROJECT_OVERVIEW.txt).
