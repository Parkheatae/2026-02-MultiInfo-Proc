# 2026-12-08 멀티미디어 정보처리 수업

- DCT를 이용하여 8x8 블록을 DCT 및 IDCT 적용
  - DCT 필터의 성질
    - DCT[0,0] : DC 영상의 평균 밝기
    - DCT[1:, 1:] : AC 성분 영상의 변화량
    - LPF, HPF
    - Vertical Filter : DCT[0, 1:] = 1 첫번째 행벡터
    - Horizontal Filter : DCT[1:, 0] = 1 첫번째 열벡터
  - Jpeg의 인코딩 방식 (자체 숙제)
    - 정리 필요 (*****)
- Hough 변환
  - 직선의 방정식을 극좌표 변환
    - 점 -> sin 곡선
    - 직선 -> 점
  - 선분 검출
    - Hough 공간의 누적 값을 이용해서 최대 값은 여러개의 점들이 교차하는 선분을 나타내기 때문에, max 값을 이용해서 선분을 검출
  - opencv의 함수
    - HoughLines : (rho, theta)의 list를 반환
    - HoughLinesP : [x1, y1, x2, y2]의 list를 반환 *
