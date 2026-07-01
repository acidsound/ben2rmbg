# BEN2 Background Remover

브라우저에서 `onnx-community/BEN2-ONNX` 모델을 실행해 업로드한 이미지를 투명 PNG로 만드는 정적 단일 페이지 웹앱입니다. 앱 서버 없이 HTML/CSS/JS만 배포하며, 이미지는 서버로 업로드하지 않고 로컬 브라우저에서 처리합니다.

## 사용 예시

![BEN2 Background Remover usage demo](assets/usage-demo.webp)

## 실행

```sh
npm install
npm run dev
```

브라우저에서 Vite가 출력한 로컬 URL을 열고 이미지를 업로드합니다.

개발 서버는 로컬 개발 편의를 위한 것입니다. 실제 앱은 백엔드 없이 정적 파일로 동작합니다.

## 빌드

```sh
npm run build
```

정적 산출물은 `dist/`에 생성됩니다.

`dist/` 폴더를 정적 호스팅에 올리면 단일 페이지 앱으로 사용할 수 있습니다.

## 메모

- 첫 실행 시 BEN2 ONNX 모델을 다운로드하므로 시간이 걸릴 수 있습니다.
- 기본 런타임은 안정성을 위해 `WASM`입니다.
- `WebGPU`는 지원 브라우저에서 더 빠를 수 있지만, 지원되지 않는 환경에서는 선택지가 비활성화됩니다.
- `WebGPU` 처리 실패 시 같은 이미지로 `WASM` fallback을 한 번 자동 시도합니다.
- 모바일 브라우저는 메모리 제한이 더 빡빡할 수 있어 업로드 제한을 데스크톱보다 낮게 잡았습니다.
- 생성형 이미지 소스에는 neutral gray background `#a8a8a8` 사용을 권장합니다.
- 결과 생성 후에는 split comparison, zoom, pan으로 원본과 투명 PNG 경계를 확인할 수 있습니다.
