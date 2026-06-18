import sys
import numpy as np
import threading
import collections
import time
from datetime import datetime
from PyQt5 import QtCore, QtWidgets, QtGui
from brainflow.data_filter import DataFilter, FilterTypes
import pyqtgraph as pg
import serial
import serial.tools.list_ports
import hdf5storage

# OpenBCI Cyton protocol 
NUM_CHANNELS = 8
PACKET_SIZE  = 33
START_BYTE   = 0xA0
STOP_BYTES   = (0xC0, 0xC1)
SCALE_UV     = (4.5 / 24.0 / (1 << 23)) * 1e6
FS           = 250
GAP_SAMPLES  = 10


# Serial reader 
class OpenBCIReader:
    def __init__(self, port: str, buffer_seconds: int = 30):
        self.port  = port
        self.fs    = FS
        self.n_eeg = NUM_CHANNELS
        buf_size   = FS * buffer_seconds

        self._eeg      = [collections.deque(maxlen=buf_size) for _ in range(NUM_CHANNELS)]
        self._ts       = collections.deque(maxlen=buf_size)
        self._lock     = threading.Lock()
        self._running  = False

        self._rec_lock   = threading.Lock()
        self._recording  = False
        self._rec_buffer = []
        self._rec_sample = 0

        self._ser = serial.Serial(
            port=port,
            baudrate=115200,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=2.0,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
        )
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()

        time.sleep(1.0)
        self._ser.write(b'b')
        time.sleep(0.3)

        self._running = True
        self._thread  = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        print(f'OpenBCI Cyton streaming on {port}')

    def start_recording(self):
        with self._rec_lock:
            self._rec_buffer = []
            self._rec_sample = 0
            self._recording  = True
        print('Recording started')

    def stop_recording(self) -> 'str | None':
        with self._rec_lock:
            self._recording = False
            buf = list(self._rec_buffer)
        if not buf:
            print('No data recorded.')
            return None

        mat_data = np.array(buf, dtype=np.float64).T
        ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
        fname = f'EEG_REC_{ts}.mat'
       
        hdf5storage.savemat(
            fname,
            {
                'y': mat_data,
                'SR': np.float64(FS)
            },
            format='7.3'
        )

        print(f'Saved {mat_data.shape[1]} samples → {fname}')
        return fname

    def stop(self):
        self._running = False
        try:
            self._ser.write(b's')
            self._ser.close()
        except Exception as e:
            print(f'Stop error: {e}')

    def get_current_board_data(self, num_samples: int) -> np.ndarray:
        with self._lock:
            n = min(num_samples, len(self._ts))
            if n == 0:
                return np.empty((NUM_CHANNELS + 1, 0))
            eeg_data = np.array([list(self._eeg[ch])[-n:] for ch in range(NUM_CHANNELS)])
            ts_data  = np.array(list(self._ts)[-n:])
        return np.vstack([eeg_data, ts_data])

    def _reader(self):
        while self._running:
            try:
                b = self._ser.read(1)
                if not b:
                    continue
                if b[0] != START_BYTE:
                    print(f'[OpenBCIReader] Skipping stray byte: 0x{b[0]:02X}')
                    continue

                rest = self._ser.read(PACKET_SIZE - 1)
                if len(rest) < PACKET_SIZE - 1:
                    print('[OpenBCIReader] Timeout reading packet body')
                    continue

                raw  = bytes([START_BYTE]) + rest
                stop = raw[PACKET_SIZE - 1]
                if stop not in STOP_BYTES:
                    print(f'[OpenBCIReader] Bad stop byte: 0x{stop:02X}')
                    continue

                eeg = self._decode_packet(raw)
                ts  = time.time()

                with self._lock:
                    for ch in range(NUM_CHANNELS):
                        self._eeg[ch].append(eeg[ch])
                    self._ts.append(ts)

                with self._rec_lock:
                    if self._recording:
                        t_sec = self._rec_sample / FS
                        self._rec_buffer.append([t_sec] + eeg)
                        self._rec_sample += 1

            except Exception as e:
                print(f'Reader error: {e}')
                break

    @staticmethod
    def _decode_packet(raw: bytes) -> list:
        eeg = []
        for ch in range(NUM_CHANNELS):
            offset = 2 + ch * 3
            b0, b1, b2 = raw[offset], raw[offset + 1], raw[offset + 2]
            value = (b0 << 16) | (b1 << 8) | b2
            if value & 0x800000:
                value |= ~0xFFFFFF
            eeg.append(value * SCALE_UV)
        return eeg


# Viewer 
class OpenBCIViewer(QtWidgets.QMainWindow):

    # Default values
    WINDOW_S  = 10
    PADDING_S = 1
    DEFAULT_LOWCUT  = 1.0
    DEFAULT_HIGHCUT = 30.0
    DEFAULT_SCALE   = 100       # µV half-range 

    def __init__(self):
        super().__init__()
        self.board       = None
        self.fs          = FS
        self.n_ch        = NUM_CHANNELS
        self.win_samples = int(self.WINDOW_S  * self.fs)
        self.pad_samples = int(self.PADDING_S * self.fs)
        self._ts_row     = self.n_ch
        self._last_t     = None
        self._t0         = None
        self._acquiring  = False

        self._scale   = self.DEFAULT_SCALE
        self._lowcut  = self.DEFAULT_LOWCUT
        self._highcut = self.DEFAULT_HIGHCUT

        self._buf  = np.full((self.n_ch, self.win_samples), np.nan)
        self._head = 0
        self._x    = np.arange(self.win_samples, dtype=float)

        self._init_ui()

        self.timer = QtCore.QTimer()
        self.timer.setInterval(20)
        self.timer.timeout.connect(self._update)

    # UI builder
    def _init_ui(self):
        self.setWindowTitle('OpenBCI Cyton EEG Viewer')
        self.resize(1250, 720)
        self.setStyleSheet('background-color: #1a1a1a;')

        # stylesheet  
        TOOLBAR_SS = '''
            QToolBar {
                background: #242424;
                border-bottom: 1px solid #3a3a3a;
                spacing: 4px;
                padding: 4px 8px;
            }
        '''
        BTN = '''
            QPushButton {{
                font-family: Monospace;
                font-size: 10px;
                font-weight: bold;
                padding: 4px 12px;
                border-radius: 3px;
                border: none;
                color: {fg};
                background: {bg};
            }}
            QPushButton:hover  {{ background: {hv}; }}
            QPushButton:disabled {{ background: {ds}; color: {dsfg}; }}
        '''
        CMB = '''
            QComboBox {
                font-family: Monospace;
                font-size: 10px;
                color: #cccccc;
                background: #2e2e2e;
                border: 1px solid #484848;
                border-radius: 3px;
                padding: 3px 6px;
                min-width: 70px;
            }
            QComboBox::drop-down { border: none; width: 18px; }
            QComboBox QAbstractItemView {
                background: #2e2e2e;
                color: #cccccc;
                selection-background-color: #3d5a80;
            }
        '''
        LBL = '''
            QLabel {
                color: #888888;
                font-family: Monospace;
                font-size: 10px;
            }
        '''
        SEP_SS = 'color: #444444; margin: 0 6px;'

        def sep():
            s = QtWidgets.QLabel('│')
            s.setStyleSheet(SEP_SS)
            return s

        def lbl(text):
            l = QtWidgets.QLabel(text)
            l.setStyleSheet(LBL)
            return l

        # Connection 
        tb1 = QtWidgets.QToolBar('Connection')
        tb1.setMovable(False)
        tb1.setStyleSheet(TOOLBAR_SS)
        self.addToolBar(tb1)

        tb1.addWidget(lbl(' PORT'))
        self.cmb_port = QtWidgets.QComboBox()
        self.cmb_port.setStyleSheet(CMB)
        self.cmb_port.setMinimumWidth(110)
        self._refresh_ports()
        tb1.addWidget(self.cmb_port)

        self.btn_refresh = QtWidgets.QPushButton('↻')
        self.btn_refresh.setStyleSheet(BTN.format(
            fg='#aaaaaa', bg='#333333', hv='#444444', ds='#222222', dsfg='#555555'))
        self.btn_refresh.setFixedWidth(28)
        self.btn_refresh.setToolTip('Refresh COM ports')
        self.btn_refresh.clicked.connect(self._refresh_ports)
        tb1.addWidget(self.btn_refresh)

        tb1.addWidget(sep())

        self.btn_connect = QtWidgets.QPushButton('⏻  CONNECT')
        self.btn_connect.setStyleSheet(BTN.format(
            fg='#c8e6ff', bg='#1a4a6e', hv='#215a88', ds='#162030', dsfg='#3a5a70'))
        self.btn_connect.clicked.connect(self._on_connect)
        tb1.addWidget(self.btn_connect)

        tb1.addWidget(sep())

        self.btn_start_acq = QtWidgets.QPushButton('▶  START ACQ')
        self.btn_start_acq.setEnabled(False)
        self.btn_start_acq.setStyleSheet(BTN.format(
            fg='#d0ffd0', bg='#1e5a1e', hv='#267026', ds='#162416', dsfg='#406040'))
        self.btn_start_acq.clicked.connect(self._on_start_acq)
        tb1.addWidget(self.btn_start_acq)

        self.btn_stop_acq = QtWidgets.QPushButton('■  STOP ACQ')
        self.btn_stop_acq.setEnabled(False)
        self.btn_stop_acq.setStyleSheet(BTN.format(
            fg='#ffd0d0', bg='#5a1e1e', hv='#702626', ds='#241616', dsfg='#604040'))
        self.btn_stop_acq.clicked.connect(self._on_stop_acq)
        tb1.addWidget(self.btn_stop_acq)

        tb1.addWidget(sep())
        self.lbl_conn = QtWidgets.QLabel('Disconnected')
        self.lbl_conn.setStyleSheet('color: #666666; font-family: Monospace; font-size: 10px;')
        tb1.addWidget(self.lbl_conn)

        # Display / filter / recording 
        tb2 = QtWidgets.QToolBar('Display & Recording')
        tb2.setMovable(False)
        tb2.setStyleSheet(TOOLBAR_SS)
        self.addToolBarBreak()
        self.addToolBar(tb2)

        # Scale
        tb2.addWidget(lbl(' SCALE'))
        self.cmb_scale = QtWidgets.QComboBox()
        self.cmb_scale.setStyleSheet(CMB)
        for v in (10, 20, 30, 50, 100, 200, 500, 1000):
            self.cmb_scale.addItem(f'{v} µV', v)
        self.cmb_scale.setCurrentIndex(4)   # 100 µV default
        self.cmb_scale.currentIndexChanged.connect(self._on_scale_changed)
        tb2.addWidget(self.cmb_scale)

        tb2.addWidget(sep())

        # Low-cut filter
        tb2.addWidget(lbl(' LO-CUT'))
        self.cmb_lowcut = QtWidgets.QComboBox()
        self.cmb_lowcut.setStyleSheet(CMB)
        for v in (0.1, 0.5, 1.0, 2.0, 4.0, 8.0):
            self.cmb_lowcut.addItem(f'{v} Hz', v)
        self.cmb_lowcut.setCurrentIndex(2)   # 1.0 Hz default
        self.cmb_lowcut.currentIndexChanged.connect(self._on_filter_changed)
        tb2.addWidget(self.cmb_lowcut)

        # High-cut filter
        tb2.addWidget(lbl(' HI-CUT'))
        self.cmb_highcut = QtWidgets.QComboBox()
        self.cmb_highcut.setStyleSheet(CMB)
        for v in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0):
            self.cmb_highcut.addItem(f'{v} Hz', v)
        self.cmb_highcut.setCurrentIndex(2)  # 30.0 Hz default
        self.cmb_highcut.currentIndexChanged.connect(self._on_filter_changed)
        tb2.addWidget(self.cmb_highcut)

        tb2.addWidget(sep())

        # Recording
        self.btn_start_rec = QtWidgets.QPushButton('⏺  START REC')
        self.btn_start_rec.setEnabled(False)
        self.btn_start_rec.setStyleSheet(BTN.format(
            fg='#ffe0c0', bg='#6e3a00', hv='#8a4a00', ds='#2a1800', dsfg='#6a4a30'))
        self.btn_start_rec.clicked.connect(self._on_start_rec)
        tb2.addWidget(self.btn_start_rec)

        self.btn_stop_rec = QtWidgets.QPushButton('⏹  STOP REC')
        self.btn_stop_rec.setEnabled(False)
        self.btn_stop_rec.setStyleSheet(BTN.format(
            fg='#ffd0d0', bg='#5a1e1e', hv='#702626', ds='#241616', dsfg='#604040'))
        self.btn_stop_rec.clicked.connect(self._on_stop_rec)
        tb2.addWidget(self.btn_stop_rec)

        tb2.addWidget(sep())
        self.lbl_status = QtWidgets.QLabel('Not recording')
        self.lbl_status.setStyleSheet('color: #666666; font-family: Monospace; font-size: 10px;')
        tb2.addWidget(self.lbl_status)

        # Central plot 
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        vbox = QtWidgets.QVBoxLayout(central)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.setSpacing(0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground('#0a0a0a')
        vbox.addWidget(self.plot_widget)

        pi = self.plot_widget.getPlotItem()
        pi.getAxis('left').hide()
        pi.getAxis('bottom').hide()

        self.plot_widget.setXRange(0, self.win_samples - 1, padding=0)
        self.plot_widget.setMouseEnabled(x=False, y=False)

        
        colors = [pg.mkColor('#00ffff')] * self.n_ch
        self.curves = [
            self.plot_widget.plot(
                self._x,
                np.full(self.win_samples, np.nan),
                pen=pg.mkPen(color=colors[i], width=1.2),
                connect='finite',
            )
            for i in range(self.n_ch)
        ]

        colors = [pg.intColor(i, hues=self.n_ch) for i in range(self.n_ch)]
        self._ch_labels = []
        for i in range(self.n_ch):
            txt = pg.TextItem(text=f'CH{i+1}', color=colors[i], anchor=(0, 1))
            txt.setFont(QtGui.QFont('Monospace', 8, QtGui.QFont.Bold))
            self.plot_widget.addItem(txt)
            self._ch_labels.append(txt)

        self._rec_dot = pg.TextItem('●', color=(220, 50, 50), anchor=(1, 0))
        self._rec_dot.setFont(QtGui.QFont('Monospace', 14, QtGui.QFont.Bold))
        self._rec_dot.setVisible(False)
        self.plot_widget.addItem(self._rec_dot)
        self._blink_state = False

        self._apply_scale()

    # Port 
    def _refresh_ports(self):
        prev = self.cmb_port.currentText() if hasattr(self, 'cmb_port') else ''
        self.cmb_port.blockSignals(True)
        self.cmb_port.clear()
        ports = sorted(p.device for p in serial.tools.list_ports.comports())
        if not ports:
            self.cmb_port.addItem('(no ports)')
        else:
            for p in ports:
                self.cmb_port.addItem(p)
            idx = self.cmb_port.findText(prev)
            if idx >= 0:
                self.cmb_port.setCurrentIndex(idx)
        self.cmb_port.blockSignals(False)

    # Scale / filter 
    def _apply_scale(self):
        spacing = self._scale * 2          # channel separation in µV
        self.plot_widget.setYRange(-spacing, self.n_ch * spacing, padding=0)
        self._spacing = spacing
        for i, lbl in enumerate(self._ch_labels):
            lbl.setPos(0, (self.n_ch - 1 - i) * spacing + spacing * 0.15)
        self._rec_dot.setPos(self.win_samples - 2, self.n_ch * spacing)
        # refresh displayed curves with new offsets
        if hasattr(self, '_buf'):
            for i in range(self.n_ch):
                y_base = (self.n_ch - 1 - i) * spacing
                self.curves[i].setData(self._x, self._buf[i] + y_base)

    def _on_scale_changed(self):
        self._scale = self.cmb_scale.currentData()
        self._apply_scale()

    def _on_filter_changed(self):
        lo = self.cmb_lowcut.currentData()
        hi = self.cmb_highcut.currentData()
        if lo >= hi:
            QtWidgets.QMessageBox.warning(
                self, 'Filter error',
                f'Low-cut ({lo} Hz) must be less than high-cut ({hi} Hz).\n'
                'Filter not changed.')
            # revert high-cut to one step above lo
            self.cmb_highcut.blockSignals(True)
            for idx in range(self.cmb_highcut.count()):
                if self.cmb_highcut.itemData(idx) > lo:
                    self.cmb_highcut.setCurrentIndex(idx)
                    break
            self.cmb_highcut.blockSignals(False)
            hi = self.cmb_highcut.currentData()
        self._lowcut  = lo
        self._highcut = hi

    # Connection / acquisition 
    def _on_connect(self):
        port = self.cmb_port.currentText()
        if not port or port == '(no ports)':
            QtWidgets.QMessageBox.warning(self, 'No port', 'Please select a valid COM port.')
            return

        # If already connected, disconnect first
        if self.board is not None:
            self._disconnect()
            return

        try:
            self.board = OpenBCIReader(port)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Connection failed', str(e))
            return

        self.btn_connect.setText('⏻  DISCONNECT')
        self.btn_connect.setStyleSheet('''
            QPushButton { font-family:Monospace; font-size:10px; font-weight:bold;
                          padding:4px 12px; border-radius:3px; border:none;
                          color:#ffd0c8; background:#5a2a1e; }
            QPushButton:hover { background:#702e20; }
        ''')
        self.cmb_port.setEnabled(False)
        self.btn_refresh.setEnabled(False)
        self.btn_start_acq.setEnabled(True)
        self.lbl_conn.setText(f'Connected: {port}')
        self.lbl_conn.setStyleSheet(
            'color: #80cc80; font-family: Monospace; font-size: 10px;')

    def _disconnect(self):
        if self._acquiring:
            self._on_stop_acq()
        if self.board:
            self.board.stop()
            self.board = None

        self.btn_connect.setText('⏻  CONNECT')
        self.btn_connect.setStyleSheet('''
            QPushButton { font-family:Monospace; font-size:10px; font-weight:bold;
                          padding:4px 12px; border-radius:3px; border:none;
                          color:#c8e6ff; background:#1a4a6e; }
            QPushButton:hover { background:#215a88; }
            QPushButton:disabled { background:#162030; color:#3a5a70; }
        ''')
        self.cmb_port.setEnabled(True)
        self.btn_refresh.setEnabled(True)
        self.btn_start_acq.setEnabled(False)
        self.btn_stop_acq.setEnabled(False)
        self.btn_start_rec.setEnabled(False)
        self.btn_stop_rec.setEnabled(False)
        self.lbl_conn.setText('Disconnected')
        self.lbl_conn.setStyleSheet(
            'color: #666666; font-family: Monospace; font-size: 10px;')
        self._refresh_ports()

    def _on_start_acq(self):
        self._acquiring = True
        self._last_t    = None
        self._t0        = None
        self._buf       = np.full((self.n_ch, self.win_samples), np.nan)
        self._head      = 0

        self.btn_start_acq.setEnabled(False)
        self.btn_stop_acq.setEnabled(True)
        self.btn_start_rec.setEnabled(True)
        self.lbl_conn.setText(f'Acquiring: {self.cmb_port.currentText()}')
        self.lbl_conn.setStyleSheet(
            'color: #80e0ff; font-family: Monospace; font-size: 10px;')
        self.timer.start()

    def _on_stop_acq(self):
        self.timer.stop()
        self._acquiring = False
        if self.board and self.board._recording:
            self.board.stop_recording()

        self.btn_start_acq.setEnabled(True)
        self.btn_stop_acq.setEnabled(False)
        self.btn_start_rec.setEnabled(False)
        self.btn_stop_rec.setEnabled(False)
        self.lbl_conn.setText(f'Connected: {self.cmb_port.currentText()}')
        self.lbl_conn.setStyleSheet(
            'color: #80cc80; font-family: Monospace; font-size: 10px;')
        self.lbl_status.setText('Not recording')
        self.lbl_status.setStyleSheet(
            'color: #666666; font-family: Monospace; font-size: 10px;')
        self._rec_dot.setVisible(False)

    # Recording 
    def _on_start_rec(self):
        self.board.start_recording()
        self.btn_start_rec.setEnabled(False)
        self.btn_stop_rec.setEnabled(True)
        self.lbl_status.setText('● Recording…')
        self.lbl_status.setStyleSheet(
            'color: #ff6060; font-family: Monospace; font-size: 10px;')
        self._rec_dot.setVisible(True)

    def _on_stop_rec(self):
        fname = self.board.stop_recording()
        self.btn_start_rec.setEnabled(True)
        self.btn_stop_rec.setEnabled(False)
        self._rec_dot.setVisible(False)
        if fname:
            self.lbl_status.setText(f'Saved → {fname}')
            self.lbl_status.setStyleSheet(
                'color: #80ff80; font-family: Monospace; font-size: 10px;')
            QtWidgets.QMessageBox.information(
                self, 'Recording saved',
                f'EEG data saved to:\n{fname}\n\n'
                f'MATLAB variables:\n'
                f'  y   — (9 × N) matrix\n'
                f'        row 1    : time axis (seconds)\n'
                f'        rows 2–9 : EEG channels CH1–CH8 (µV)\n'
                f'  SR  — sampling frequency ({FS} Hz)'
            )
        else:
            self.lbl_status.setText('Nothing to save.')
            self.lbl_status.setStyleSheet(
                'color: #aaaaaa; font-family: Monospace; font-size: 10px;')

    # Main loop
    def _update(self):
        if not self.board or not self._acquiring:
            return

        if self.board._recording:
            self._blink_state = not self._blink_state
            self._rec_dot.setVisible(self._blink_state)

        fetch = self.win_samples + self.pad_samples
        data  = self.board.get_current_board_data(fetch)
        if data.shape[1] < self.pad_samples + 50:
            return

        wall_ts  = data[self._ts_row, :]
        latest_t = wall_ts[-1]

        if self._t0 is None:
            self._t0 = wall_ts[0]

        if self._last_t is not None and latest_t <= self._last_t:
            return

        if self._last_t is None:
            new_n = data.shape[1] - self.pad_samples
        else:
            dt    = latest_t - self._last_t
            new_n = max(1, min(int(round(dt * self.fs)),
                               data.shape[1] - self.pad_samples))
        self._last_t = latest_t

        eeg     = data[:self.n_ch, :]
        spacing = self._spacing

        for i in range(self.n_ch):
            raw = np.copy(eeg[i])
            DataFilter.detrend(raw, 0)

            # Apply bandpass using current UI filter settings
            lo = self._lowcut
            hi = self._highcut
            if lo > 0 and hi > lo:
                DataFilter.perform_bandpass(raw, self.fs, lo, hi, 4,
                                            FilterTypes.BUTTERWORTH.value, 0)

            # Notch filters (50 & 60 Hz)
            DataFilter.perform_bandstop(raw, self.fs, 48.0, 52.0, 4,
                                        FilterTypes.BUTTERWORTH.value, 0)

            fresh = raw[self.pad_samples:][-new_n:]

            end = self._head + new_n
            if end <= self.win_samples:
                self._buf[i, self._head:end] = fresh
                gap_end = min(end + GAP_SAMPLES, self.win_samples)
                self._buf[i, end:gap_end] = np.nan
            else:
                part1 = self.win_samples - self._head
                self._buf[i, self._head:] = fresh[:part1]
                part2 = new_n - part1
                self._buf[i, :part2] = fresh[part1:]
                gap_end = min(part2 + GAP_SAMPLES, self.win_samples)
                self._buf[i, part2:gap_end] = np.nan

            y_base = (self.n_ch - 1 - i) * spacing
            self.curves[i].setData(self._x, self._buf[i] + y_base)

        self._head = (self._head + new_n) % self.win_samples

    # Close
    def closeEvent(self, event):
        self.timer.stop()
        if self.board:
            if self.board._recording:
                self.board.stop_recording()
            self.board.stop()
        event.accept()


#  Main 
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    viewer = OpenBCIViewer()
    viewer.show()
    sys.exit(app.exec_())
