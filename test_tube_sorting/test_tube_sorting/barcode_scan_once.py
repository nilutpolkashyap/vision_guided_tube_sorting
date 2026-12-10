#!/usr/bin/env python3
"""Headless stepped joint-6 scan; print the first Code 128 read and exit."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions

from .barcode_step_scan import BarcodeStepScan, ScanCancelled


class BarcodeScanOnce(BarcodeStepScan):
    def __init__(self):
        super().__init__(node_name='barcode_scan_once', default_overrides={
            'start_degrees': -140., 'end_degrees': 140., 'step_degrees': 20.,
            'scan_seconds': 1., 'joint_speed_deg_s': 30.,
            'csv_file': '/tmp/barcode_angles.csv',
            'confirm_frames': 1, 'stop_on_read': True,
            'show_window': False, 'keep_window_open': False,
        })

    def render(self):
        # No window or annotated-image rendering in this headless executable.
        pass

    def scan_at_angle(self):
        row = super().scan_at_angle()
        if row['read']:
            print('BARCODE DETECTED: '+', '.join(row['payloads']), flush=True)
        return row

    def status(self, phase, detail):
        if phase == 'COMPLETE':
            codes = sorted({code for row in self.rows for code in row['payloads']})
            detail = ('Read '+', '.join(codes)+'; exiting at the detected angle'
                      if codes else 'No barcode detected across the scan range; exiting')
        super().status(phase, detail)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node, code = None, 1
    try:
        node = BarcodeScanOnce()
        node.run()
        code = 0 if any(row['read'] for row in node.rows) else 2
        if code == 2:
            print('NO BARCODE DETECTED', flush=True)
    except (KeyboardInterrupt, ScanCancelled, ExternalShutdownException):
        code = 130
        if node is not None:
            node.cancel()
    except Exception as error:
        if node is not None:
            node.cancel()
            node.status('ERROR', str(error))
            node.get_logger().error(f'Barcode scan stopped: {error}; no automatic retry or release')
        else:
            print(f'Barcode scan configuration error: {error}', flush=True)
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
