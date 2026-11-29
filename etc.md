# 류정현 기록 모음

## 포스터 내용

### 1. 서론

게임 유통 플랫폼인 스팀에는 매년 수천개의 신작이 출시되기 때문에 시장 경쟁이 극도로 치열함.<br>
때문에 스팀 게임 데이터셋을 기반으로 인기 게임들의 공통적 특징을 도출하고, 이를 바탕으로 신작 게임의 성공 여부를 사전에 예측하고자 함.<br>
스팀에 출시한 약 89000개의 게임 데이터에서 리뷰 수를 기반으로 K-means 알고리즘을 통해 게임을 3가지로 군집화함.<br>
군집화 된 게임 중에서 게임 출시 전 미리 결정 가능한 요소를 기반으로 XGBoost 알고리즘을 통해 신작 게임이 어느 군집에 속할 지 예측함.

## 결측치 정리 방안

플레이타임 4개, num_reviews_recent, pct_pos_recent, metacritic_score는 군집화에서 제외합니다.<br>
리뷰는 positive와 negative만 쓰고, 비율은 직접 계산하거나 아예 positive 총합으로 단순화합니다.<br>
estimated_owners는 구간의 중앙값으로 변환하고, peak_ccu, positive, negative는 log1p를 적용합니다.<br>
예측용 특성에서는 windows와 required_age를 빼고 developers와 publishers는 상위 N개로 묶습니다.

**(11.04 수정)**

군집화 모델에서 사용할 값을 positive 및 negative 값의 합으로 결정 결측치는 두개의 값이 전부 0이거나, -1인 값을 제외함.
