import numpy as np
from actions import Action


class IndianMarketCosts:
    @classmethod
    def calculate_total_cost(cls, position_value, is_entry=True, is_buy=True):
        return 0.0003


class VecTradingEnv:

    def __init__(
        self,
        data,
        feature_builder,
        capital=1_000_000,
        max_position_value=500_000
    ):

        self.fb = feature_builder
        self.initial_capital = capital
        self.max_position_value = max_position_value

        self.close = data["Close"].values
        self.dates = data["Date"].values
        self.data = feature_builder.data

        self.max_idx = len(self.data) - 1

        sample_state = self.fb.get_features(
            env_id=0,
            idx=min(100, self.max_idx),
            position=0,
            trades_left=15,
            current_capital=capital
        )

        self.state_dim = len(sample_state)

        self.reset_statistics()

    def reset_statistics(self):

        self.total_gross_pnl = 0.0
        self.total_costs = 0.0

        self.wins = 0
        self.losses = 0

        self.win_amount = 0.0
        self.loss_amount = 0.0

    def reset(self, start_indices):

        self.start_indices = np.array(start_indices, dtype=np.int64)

        self.N = len(self.start_indices)

        self.idx = self.start_indices.copy()

        self.position = np.zeros(self.N, dtype=np.float32)

        self.entry_price = np.zeros(self.N, dtype=np.float32)

        self.trades_left = np.full(
            self.N,
            15,
            dtype=np.int8
        )

        self.current_day = self.dates[self.idx].copy()

        self.env_capital = np.full(
            self.N,
            self.initial_capital,
            dtype=np.float32
        )

        self.trade_count = np.zeros(
            self.N,
            dtype=np.int32
        )

        for i in range(self.N):

            self.fb.reset_episode_state(i)

            self.fb.update_capital_state(
                i,
                self.initial_capital
            )

        return self._get_states()

    def _get_states(self):

        states = np.zeros(
            (self.N, self.state_dim),
            dtype=np.float32
        )

        for i in range(self.N):

            safe_idx = min(
                self.idx[i],
                self.max_idx
            )

            states[i] = self.fb.get_features(
                env_id=i,
                idx=safe_idx,
                position=np.sign(self.position[i]),
                trades_left=self.trades_left[i],
                current_capital=self.env_capital[i]
            )

        return states

    def get_action_mask(self, i):

        mask = np.ones(
            len(Action),
            dtype=bool
        )

        if self.position[i] != 0:

            mask[Action.BUY.value] = False
            mask[Action.SELL.value] = False

        else:

            mask[Action.EXIT.value] = False

        if self.trades_left[i] <= 0:

            mask[Action.BUY.value] = False
            mask[Action.SELL.value] = False

        return mask

    def step(self, actions):

        HOLD_PENALTY = -1e-6
        TIME_PENALTY = -1e-7

        SLIPPAGE_MULT = 0.1

        GOOD_TRADE_BONUS = 0.001
        GREAT_TRADE_BONUS = 0.002

        rewards = np.zeros(
            self.N,
            dtype=np.float32
        )

        dones = np.zeros(
            self.N,
            dtype=bool
        )

        for i in range(self.N):

            if self.idx[i] >= self.max_idx:

                dones[i] = True
                continue

            action = Action(actions[i])

            price = self.close[self.idx[i]]

            row = self.data.iloc[self.idx[i]]

            atr = row["atr"]

            if np.isnan(atr):
                atr = 0.0

            # -------------------------
            # Sanitize
            # -------------------------

            if action == Action.BUY and self.position[i] != 0:
                action = Action.HOLD

            elif action == Action.SELL and self.position[i] != 0:
                action = Action.HOLD

            elif action == Action.EXIT and self.position[i] == 0:
                action = Action.HOLD

            exec_price = price

            if action in (
                Action.BUY,
                Action.SELL
            ):

                direction = (
                    1 if action == Action.BUY
                    else -1
                )

                slip = (
                    SLIPPAGE_MULT
                    * atr
                    * direction
                )

                exec_price = price + slip

            # =========================
            # ENTRY
            # =========================

            if (
                action in (Action.BUY, Action.SELL)
                and self.position[i] == 0
                and self.trades_left[i] > 0
            ):

                size = 1.0

                if atr > 0:

                    risk = (
                        0.005
                        * self.env_capital[i]
                    )

                    size = min(
                        self.max_position_value,
                        risk / atr
                    )

                size = max(1.0, size)

                position_value = (
                    size
                    * exec_price
                )

                is_buy = (
                    action == Action.BUY
                )

                cost_frac = (
                    IndianMarketCosts.calculate_total_cost(
                        position_value,
                        True,
                        is_buy
                    )
                )

                cost = (
                    position_value
                    * cost_frac
                )

                self.position[i] = (
                    size if is_buy else -size
                )

                self.entry_price[i] = exec_price

                self.trades_left[i] -= 1

                self.trade_count[i] += 1

                self.env_capital[i] -= cost

            # =========================
            # EXIT
            # =========================

            elif (
                action == Action.EXIT
                and self.position[i] != 0
            ):

                self.trade_count[i] += 1

                exit_direction = (
                    1 if self.position[i] > 0
                    else -1
                )

                exit_slip = (
                    SLIPPAGE_MULT
                    * atr
                    * (-exit_direction)
                )

                exit_price = (
                    price + exit_slip
                )

                position_value = (
                    abs(self.position[i])
                    * exit_price
                )

                is_buy = (
                    self.position[i] < 0
                )

                cost_frac = (
                    IndianMarketCosts.calculate_total_cost(
                        position_value,
                        False,
                        is_buy
                    )
                )

                pnl = (
                    exit_price
                    - self.entry_price[i]
                ) * self.position[i]

                cost = (
                    position_value
                    * cost_frac
                )

                net_pnl = pnl - cost

                risk_amount = (
                        self.env_capital[i]
                        * 0.005
                )

                trade_reward = (
                        net_pnl
                        / (risk_amount + 1e-8)
                )

                rewards[i] += np.clip(
                    trade_reward,
                    -5.0,
                    5.0
                )

                self.env_capital[i] += net_pnl

                self.total_gross_pnl += pnl
                self.total_costs += cost

                if net_pnl > 0:

                    self.wins += 1
                    self.win_amount += net_pnl

                else:

                    self.losses += 1
                    self.loss_amount += abs(net_pnl)


                self.position[i] = 0.0

            # =========================
            # HOLDING
            # =========================

            if self.position[i] != 0:

                next_idx = min(
                    self.idx[i] + 1,
                    self.max_idx
                )

                next_price = self.close[next_idx]

                unrealized_pnl = (
                                         next_price -
                                         self.entry_price[i]
                                 ) * self.position[i]

                risk_amount = (
                        self.env_capital[i]
                        * 0.005
                )

                rewards[i] += 0.01 * np.clip(
                    unrealized_pnl /
                    (risk_amount + 1e-8),
                    -5.0,
                    5.0
                )

                rewards[i] += TIME_PENALTY

            elif action == Action.HOLD:

                rewards[i] += HOLD_PENALTY

            # =========================
            # STEP
            # =========================

            self.idx[i] += 1

            if self.idx[i] >= self.max_idx:

                dones[i] = True
                continue

            # =========================
            # END OF DAY EXIT
            # =========================

            if self.dates[self.idx[i]] != self.current_day[i]:

                if self.position[i] != 0:

                    eod_price = (
                        self.close[
                            self.idx[i] - 1
                        ]
                    )

                    pnl = (
                        eod_price
                        - self.entry_price[i]
                    ) * self.position[i]

                    position_value = (
                        abs(self.position[i])
                        * eod_price
                    )

                    is_buy = (
                        self.position[i] < 0
                    )

                    cost_frac = (
                        IndianMarketCosts.calculate_total_cost(
                            position_value,
                            False,
                            is_buy
                        )
                    )

                    cost = (
                        position_value
                        * cost_frac
                    )

                    net_pnl = pnl - cost

                    risk_amount = (
                            self.env_capital[i]
                            * 0.005
                    )

                    trade_reward = (
                            net_pnl
                            / (risk_amount + 1e-8)
                    )

                    rewards[i] += np.clip(
                        trade_reward,
                        -5.0,
                        5.0
                    )

                    self.env_capital[i] += net_pnl

                    self.total_gross_pnl += pnl
                    self.total_costs += cost

                    if net_pnl > 0:

                        self.wins += 1
                        self.win_amount += net_pnl

                    else:

                        self.losses += 1
                        self.loss_amount += abs(net_pnl)

                    self.position[i] = 0.0

                self.current_day[i] = (
                    self.dates[self.idx[i]]
                )

                dones[i] = True

            rewards[i] = np.clip(
                rewards[i],
                -5.0,
                5.0
            )

        return (
            self._get_states(),
            rewards,
            dones
        )