"""

Training loop for the DQN agent.

"""

import numpy as np

import time

import config

from data.fetcher import fetcher

from data.features import feature_engineer

from env.btc_env import BTCPredictionEnv

from agent.dqn_agent import DQNAgent





def train(num_episodes: int = None, save_every: int = 50):

    """Main training loop."""

    num_episodes = num_episodes or config.NUM_EPISODES



    print("=" * 60)

    print("  BTC 5-Min RL Prediction — Training")

    print("=" * 60)



    # Fetch data

    df = fetcher.fetch_historical(limit=config.FETCH_LIMIT)



    # Create environments

    train_env = BTCPredictionEnv(df, mode="train")

    val_env = BTCPredictionEnv(df, mode="val")



    # Create agent

    agent = DQNAgent()



    # Try loading existing model

    agent.load()



    # Training metrics

    best_val_accuracy = 0.0

    episode_rewards = []

    episode_accuracies = []



    for episode in range(1, num_episodes + 1):

        state, _ = train_env.reset()

        episode_reward = 0.0

        episode_loss = 0.0

        steps = 0



        done = False

        while not done:

            action = agent.select_action(state, training=True)

            next_state, reward, terminated, truncated, info = train_env.step(action)

            done = terminated or truncated



            agent.store_transition(state, action, reward, next_state, done)

            loss = agent.train_step()



            state = next_state

            episode_reward += reward

            episode_loss += loss

            steps += 1



        # Episode stats

        accuracy = info["accuracy"]

        avg_loss = episode_loss / max(steps, 1)

        episode_rewards.append(episode_reward)

        episode_accuracies.append(accuracy)



        # Log every 10 episodes

        if episode % 10 == 0:

            avg_reward_10 = np.mean(episode_rewards[-10:])

            avg_acc_10 = np.mean(episode_accuracies[-10:])

            print(

                f"[EP {episode:4d}/{num_episodes}] "

                f"Reward: {episode_reward:8.1f} (avg10: {avg_reward_10:8.1f}) | "

                f"Acc: {accuracy:.1%} (avg10: {avg_acc_10:.1%}) | "

                f"Loss: {avg_loss:.4f} | "

                f"eps: {agent.epsilon:.4f} | "

                f"Buffer: {len(agent.replay_buffer)}"

            )



        # Validation every 25 episodes

        if episode % 25 == 0:

            val_accuracy = validate(agent, val_env)

            print(f"  -> Validation Accuracy: {val_accuracy:.1%}")



            if val_accuracy > best_val_accuracy:

                best_val_accuracy = val_accuracy

                agent.save()

                print(f"  -> New best! Saved model (val_acc: {best_val_accuracy:.1%})")



        # Periodic save

        if episode % save_every == 0:

            agent.save(f"saved_models/dqn_btc_ep{episode}.pt")



    # Final save

    agent.save()



    print("\n" + "=" * 60)

    print(f"  Training Complete!")

    print(f"  Best Validation Accuracy: {best_val_accuracy:.1%}")

    print(f"  Final Epsilon: {agent.epsilon:.4f}")

    print("=" * 60)



    return agent





def validate(agent: DQNAgent, env: BTCPredictionEnv) -> float:

    """Run one full validation episode."""

    state, _ = env.reset()

    done = False



    while not done:

        action = agent.select_action(state, training=False)

        state, _, terminated, truncated, info = env.step(action)

        done = terminated or truncated



    return info["accuracy"]





if __name__ == "__main__":

    train()
